"""Portable, small fixed-geometry GPAW validation jobs; no geometry optimization."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from importlib.metadata import version
from pathlib import Path

from dopingflow.gpaw_xc import gpaw_xc_argument


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prepare_job(folder, atoms, *, ecut=500., kpts=(1, 1, 1), xc="r2scan",
                magmoms=None, triplet=False, maxiter=250, max_atoms=240,
                smearing=.05):
    from ase.io import write
    folder = Path(folder)
    require(0 < len(atoms) <= max_atoms,
            f"Cell has {len(atoms)} atoms, exceeding permitted size {max_atoms}")
    require(ecut > 0 and smearing >= 0 and len(kpts) == 3
            and all(int(x) == x and x > 0 for x in kpts), "Invalid GPAW settings")
    require(atoms.pbc.all(), "PW benchmark requires periodic cell (isolated molecules in vacuum box)")
    magmoms = list(magmoms if magmoms is not None else [0.] * len(atoms))
    require(len(magmoms) == len(atoms) and all(math.isfinite(x) for x in magmoms), "Invalid magmoms")
    if triplet:
        require(atoms.get_chemical_formula() == "O2", "Triplet preset requires O2")
        magmoms = [1., 1.]
        kpts = (1, 1, 1)
    folder.mkdir(parents=True, exist_ok=True)
    require(not (folder/"gpaw_job.json").exists(), f"Job already exists: {folder}")
    # ASE VASP format preserves ordering, unlike sorting by symbol.
    write(folder/"POSCAR", atoms, format="vasp", sort=False, direct=True, vasp5=True)
    record = dict(schema=1, backend="gpaw", geometry_sha256=sha(folder/"POSCAR"),
                  n_atoms=len(atoms), symbols=atoms.get_chemical_symbols(),
                  xc=gpaw_xc_argument(xc), ecut=float(ecut), kpts=list(map(int,kpts)),
                  smearing=float(smearing), maxiter=int(maxiter), spinpol=True,
                  magmoms=magmoms, triplet=bool(triplet), charge=0,
                  convergence={"energy":1e-5,"density":1e-5,"eigenstates":4e-8},
                  purpose="static electronic energy and forces; no ionic relaxation")
    dump(folder/"gpaw_job.json",record)
    return record


def valid_result(folder):
    folder=Path(folder)
    job=read(folder/"gpaw_job.json")
    result=read(folder/"gpaw_result.json")
    require(job["geometry_sha256"]==sha(folder/"POSCAR") and
            result["input_sha256"]==sha(folder/"gpaw_job.json") and
            result["geometry_sha256"]==sha(folder/"POSCAR"),
            f"Input/result provenance mismatch: {folder}")
    require(result["converged"] is True and math.isfinite(result["energy_eV"])
            and math.isfinite(result["fmax_eV_A"]), f"Incomplete/nonfinite result: {folder}")
    return result


def run_job(folder, *, max_atoms=240, retry=False):
    import gpaw
    import numpy as np
    from ase.io import read as ase_read
    from gpaw import GPAW, PW, FermiDirac
    from gpaw.mpi import world
    folder=Path(folder).resolve()
    job=read(folder/"gpaw_job.json")
    require(job["geometry_sha256"]==sha(folder/"POSCAR"), "Changed POSCAR")
    require(job["backend"]=="gpaw" and job["schema"]==1, "Unsupported input")
    atoms=ase_read(folder/"POSCAR",format="vasp")
    require(len(atoms)==job["n_atoms"] and atoms.get_chemical_symbols()==job["symbols"]
            and len(atoms)<=max_atoms, "Unexpected atoms or above requested limit")
    if (folder/"gpaw_result.json").exists():
        old=valid_result(folder)
        if world.rank==0:
            print("Already completed:",folder,old["energy_eV"],flush=True)
        return old
    # Keep failed log for inspection; never overwrite it implicitly.
    if (folder/"gpaw.txt").exists() and not retry:
        raise FileExistsError(f"Existing log {folder/'gpaw.txt'}; use --retry after inspecting it")
    if world.rank==0 and (folder/"gpaw.txt").exists():
        index=1
        while (folder/f"gpaw_attempt_{index}.txt").exists():
            index+=1
        (folder/"gpaw.txt").rename(folder/f"gpaw_attempt_{index}.txt")
    world.barrier()
    atoms.set_initial_magnetic_moments(job["magmoms"])
    # Old GPAW API supports Libxc meta-GGA and FermiDirac(fixmagmom).
    calc=GPAW(mode=PW(job["ecut"]),xc=job["xc"],spinpol=True,charge=0,
              kpts={"size":tuple(job["kpts"]),"gamma":True},
              occupations=FermiDirac(job["smearing"],fixmagmom=job["triplet"]),
              convergence=job["convergence"],maxiter=job["maxiter"],
              symmetry="off",txt=str(folder/"gpaw.txt"))
    atoms.calc=calc
    e=float(atoms.get_potential_energy())  # ASE zero-smearing extrapolation
    f=float(np.linalg.norm(atoms.get_forces(),axis=1).max())
    require(calc.scf.converged and math.isfinite(e) and math.isfinite(f),"SCF unconverged or invalid")
    moments=atoms.get_magnetic_moments().tolist()
    magnetic_moment=float(atoms.get_magnetic_moment())
    if job["triplet"]:
        require(abs(magnetic_moment-2.)<.05,"O2 triplet total moment not retained")
    # GPAW setup fingerprint if exposed; record the actual search path as well.
    fingerprints={}
    for i,el in enumerate(job["symbols"]):
        setup=calc.wfs.setups[i]
        fp=getattr(setup,"fingerprint",None)
        fingerprints[el]=str(fp) if fp is not None else "unavailable"
    result=dict(converged=True,backend="gpaw",gpaw_version=version("gpaw"),ase_version=version("ase"),
                numpy_version=version("numpy"),mpi_ranks=int(world.size),setup_paths=list(map(str,gpaw.setup_paths)),
                setup_fingerprints=fingerprints,xc=job["xc"],input_sha256=sha(folder/"gpaw_job.json"),
                geometry_sha256=sha(folder/"POSCAR"),energy_eV=e,fmax_eV_A=f,
                total_magnetic_moment=magnetic_moment,site_magnetic_moments=moments)
    if world.rank==0:
        dump(folder/"gpaw_result.json",result)
        print(f"{folder.name}: E={e:.8f} eV, max force={f:.5f} eV/A",flush=True)
    world.barrier()
    return result


def prepare_refs(args):
    """Reuse verified, small relaxed reference geometries; no ML or DFT calls."""
    from ase.io import read as ase_read
    from collections import Counter
    source=Path(args.references).resolve()
    ref=read(source)["references"]
    out=Path(args.out).resolve()
    require(not out.exists(),f"Output exists: {out}")
    names=args.phase
    require(len(set(names))==len(names),"Duplicate phases")
    moments_by_element={}
    for arg in args.magmom:
        el,sep,value=arg.partition("=")
        require(sep and re.fullmatch(r"[A-Z][a-z]?",el),"Expected ELEMENT=MOMENT")
        value=float(value)
        require(math.isfinite(value) and el not in moments_by_element,"Invalid or duplicate magnetic seed")
        moments_by_element[el]=value
    entries=[]
    for name in names:
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",name) is not None and name in ref,f"Unknown phase {name}")
        row=ref[name]
        p=source.parent/"relaxed"/"refs"/f"{name}_relaxed.POSCAR"
        if not p.is_file():
            p=Path(row["relaxed_poscar"])
        require(row["converged"] is True and sha(p)==row["relaxed_sha256"],f"Invalid source {name}")
        atoms=ase_read(p,format="vasp")
        require(len(atoms)<=args.max_atoms,f"{name} has {len(atoms)} atoms; exceeds size limit")
        counts=Counter(atoms.get_chemical_symbols())
        expected=row["reduced_composition"]
        require(set(counts)==set(expected) and all(
            abs(counts[k]/sum(counts.values())-expected[k]/sum(expected.values()))<1e-9
            for k in counts),f"Reference identity mismatch {name}")
        if name=="O2":
            require(len(atoms)==2,"Expected one O2 molecule")
        entries.append((name,p,atoms,row,dict(counts)))
    out.mkdir(parents=True)
    records=[]
    for name,p,atoms,row,counts in entries:
        moments=[moments_by_element.get(x,0.) for x in atoms.get_chemical_symbols()]
        prepare_job(out/name,atoms,ecut=args.ecut,kpts=args.kpts,xc=args.xc,
                    magmoms=moments,triplet=name=="O2",max_atoms=args.max_atoms)
        records.append(dict(name=name,composition=counts,n_atoms=len(atoms),
                            source=str(p),source_sha256=sha(p),reference_energy_eV=float(row["E_total_eV"]),reference_backend=row.get("backend","unknown"),
                            job_sha256=sha(out/name/"gpaw_job.json")))
    dump(out/"pilot_manifest.json",dict(status="screening only; not converged formation energetics",
         references_sha256=sha(source),records=records))
    (out/"joblist.txt").write_text("".join(x["name"]+"\n" for x in records))
    print(f"Prepared {len(records)} small reference jobs; no DFT run. {out}")


def collect_refs(args):
    out=Path(args.out).resolve()
    manifest=read(out/"pilot_manifest.json")
    results={}
    for r in manifest["records"]:
        key=r["name"]
        try:
            require(sha(out/key/"gpaw_job.json")==r["job_sha256"],"Job changed")
            results[key]=valid_result(out/key)
        except (ValueError,OSError,KeyError) as exc:
            print(f"{key}: incomplete: {exc}")
    elemental=[next(iter(r["composition"])) for r in manifest["records"] if len(r["composition"])==1]
    require(len(elemental)==len(set(elemental)),"Choose one elemental reference per element for formation comparisons")
    require(len({r["reference_backend"] for r in manifest["records"]})==1,"Mixed original reference backends")
    comparisons=[]
    for r in manifest["records"]:
        key=r["name"]
        comp=r["composition"]
        if len(comp)<2 or key not in results:
            continue
        mu_ref={next(iter(x["composition"])):x["reference_energy_eV"]/x["n_atoms"]
                 for x in manifest["records"] if len(x["composition"])==1}
        mu_dft={next(iter(x["composition"])):results[x["name"]]["energy_eV"]/x["n_atoms"]
                 for x in manifest["records"] if len(x["composition"])==1 and x["name"] in results}
        if set(comp)<=set(mu_ref) and set(comp)<=set(mu_dft):
            # Reject inconsistent software or PAW identifiers across the cycle.
            involved=[results[key]]+[results[x["name"]] for x in manifest["records"]
                    if x["name"] in results and len(x["composition"])==1
                    and next(iter(x["composition"])) in comp]
            require(len({x["gpaw_version"] for x in involved})==1 and
                    len({json.dumps(x["xc"],sort_keys=True) for x in involved})==1,
                    "Inconsistent GPAW version/XC in formation cycle")
            for el in comp:
                fps={x["setup_fingerprints"][el] for x in involved if el in x["setup_fingerprints"]}
                require(len(fps)==1 and "unavailable" not in fps,f"Missing or inconsistent PAW setup fingerprint for {el}")
            em=(r["reference_energy_eV"]-sum(n*mu_ref[k] for k,n in comp.items()))/r["n_atoms"]
            ed=(results[key]["energy_eV"]-sum(n*mu_dft[k] for k,n in comp.items()))/r["n_atoms"]
            comparisons.append(dict(phase=key,reference_formation_eV_per_atom=em,
                gpaw_formation_eV_per_atom=ed,reference_minus_gpaw_eV_per_atom=em-ed))
    summary=dict(status="diagnostic only: fixed geometry and untested convergence",
        completed=len(results),total=len(manifest["records"]),formation_comparisons=comparisons)
    dump(out/"pilot_summary.json",summary)
    print(json.dumps(summary,indent=2))


def prepare_structure(args):
    from ase.io import read as ase_read
    atoms=ase_read(args.structure)
    moments=atoms.get_initial_magnetic_moments()
    require(Path(args.out).exists() is False,"Select a new output directory")
    prepare_job(args.out,atoms,ecut=args.ecut,kpts=args.kpts,xc=args.xc,
                magmoms=moments,triplet=args.triplet,max_atoms=args.max_atoms)
    print(f"Prepared one static GPAW job: {args.out}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    q=sub.add_parser("prepare-structure",help="Prepare an arbitrary ASE-readable periodic structure")
    q.add_argument("--structure",required=True)
    q.add_argument("--out",required=True)
    q.add_argument("--xc",default="r2scan")
    q.add_argument("--ecut",type=float,default=400.)
    q.add_argument("--kpts",nargs=3,type=int,default=[1,1,1])
    q.add_argument("--max-atoms",type=int,default=32)
    q.add_argument("--triplet",action="store_true",help="Constrain a molecular O2 triplet")
    q.set_defaults(func=prepare_structure)
    p=sub.add_parser("prepare-refs")
    p.add_argument("--references",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--phase",action="append",required=True,help="Reference name; repeat for each phase")
    p.add_argument("--magmom",action="append",default=[],metavar="ELEMENT=MOMENT",help="Optional initial atomic spin moments in Bohr magnetons")
    p.add_argument("--xc",default="r2scan")
    p.add_argument("--ecut",type=float,default=400.)
    p.add_argument("--kpts",type=int,nargs=3,default=[1,1,1])
    p.add_argument("--max-atoms",type=int,default=32)
    p.set_defaults(func=prepare_refs)
    r=sub.add_parser("run")
    r.add_argument("--job",required=True)
    r.add_argument("--max-atoms",type=int,default=240)
    r.add_argument("--retry",action="store_true")
    r.set_defaults(func=lambda a:run_job(a.job,max_atoms=a.max_atoms,retry=a.retry))
    c=sub.add_parser("collect-refs")
    c.add_argument("--out",required=True)
    c.set_defaults(func=collect_refs)
    a=parser.parse_args()
    a.func(a)


if __name__=="__main__":
    main()
