#!/usr/bin/env python3
"""Build frozen CUDA configurations on Linux."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
PRESETS = ("fast", "compact43", "support", "early", "mid", "range98", "focus1", "focus2", "aperture3", "fan45", "triangle61", "broad28")


def sources(preset, config):
    # Historical configurations share unchanged files with the fast snapshot.
    standalone = preset in ("fast", "compact43")
    target = ROOT / "engine" / preset if standalone else ROOT / "build" / (preset + "-sources")
    for key in config["source_files"]:
        src = target / key if standalone else ROOT / "variants" / config.get("variant", preset) / key
        if not standalone and not src.exists():
            src = ROOT / "engine/fast" / key
        if not standalone:
            dest = target / key
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dest)
    return target


def opencv(prefix):
    if prefix:
        inc = Path(prefix).resolve() / "include/opencv4"
        lib = Path(prefix).resolve() / "lib"
        if not (inc / "opencv2/core.hpp").exists():
            raise SystemExit(f"OpenCV headers missing in {inc}")
        return ["-isystem", str(inc)], [f"-L{lib}", f"-Wl,-rpath,{lib}",
                                        "-lopencv_imgproc", "-lopencv_imgcodecs", "-lopencv_core"]
    def flags(key):
        return shlex.split(subprocess.check_output(["pkg-config", key, "opencv4"], text=True))
    return flags("--cflags"), flags("--libs")


def build(args, preset):
    home = os.environ.get("CUDA_HOME")
    compiler = str(Path(home) / "bin/nvcc") if home else shutil.which("nvcc")
    if not compiler or not Path(compiler).exists():
        raise SystemExit("Set CUDA_HOME to the CUDA toolkit directory or put nvcc on PATH.")
    cuda = Path(compiler).resolve().parents[1]
    target = cuda / "targets/x86_64-linux"
    if not target.is_dir():
        target = cuda
    lib = next((p for p in [target / "lib", target / "lib64", cuda / "lib64"]
                if (p / "libcudart_static.a").exists()), None)
    if lib is None:
        raise SystemExit("Install the CUDA static runtime library.")
    cxx = os.environ.get("HOST_CXX", "g++")
    cvinc, cvlibs = opencv(args.opencv)
    config = json.loads((ROOT / "configs" / (preset + ".json")).read_text())
    work = sources(preset, config)
    out = ROOT / "build" / (preset + "-objects")
    out.mkdir(parents=True, exist_ok=True)
    inc = (["-Iadaptive"] if preset != "compact43" else []) + [
        "-Ifaithful", "-Iinput", *cvinc, "-isystem", str(target / "include")]
    nv = [compiler, "-ccbin", cxx, "-std=c++17", "-O3", "--use_fast_math", "-lineinfo",
          "-Xcompiler=-fopenmp,-march=native", "-arch=sm_" + args.arch, *inc]
    cpu = [cxx, "-std=c++17", "-O3", "-ffast-math", "-fopenmp", "-march=native", *inc]
    main = [*nv, "--maxrregcount=128"]
    core = [(nv, "faithful/fusion.cu"), (nv, "input/pictures.cu"), (cpu, "faithful/edges.cpp")]
    if preset in ("focus1", "focus2", "aperture3"):
        nv.extend(["-Ifocus", "-Ioutput"])
        jobs = [(nv, "focus/run.cu"), (nv, "input/pictures.cu")]
    elif preset != "compact43":
        jobs = core + [([*main, "-DIDPE_BOOTSTRAP"], "faithful/run.cu")]
        jobs += [(nv, f"adaptive/{u}.cu") for u in config["units"]]
    else:
        jobs = [(main, "faithful/run.cu"), core[2], core[0], core[1]]

    def compile_unit(task):
        flags, file = task
        obj = out / (file.replace("/", "-") + ".o")
        print(f"[{preset}] {file}", flush=True)
        subprocess.run([*flags, "-c", file, "-o", str(obj)], cwd=work, check=True)
        return str(obj)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        objects = list(pool.map(compile_unit, jobs))
    exe = ROOT / "build" / preset
    subprocess.run([cxx, "-fopenmp", *objects, f"-L{lib}", *cvlibs, "-lcudart_static",
                    "-ldl", "-pthread", "-lrt", "-o", str(exe)], check=True)
    print(f"Built {exe}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", nargs="?", choices=[*PRESETS, "both"], default="both")
    parser.add_argument("--arch", default="120", help="SM number, default 120 for RTX 5090")
    parser.add_argument("--opencv", default=os.environ.get("OPENCV_PREFIX"), help="OpenCV 4 prefix in place of pkg-config")
    parser.add_argument("-j", "--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1 or not args.arch.isdigit():
        parser.error("Use a positive job count and numeric SM number.")
    for name in (["compact43", "fast"] if args.preset == "both" else [args.preset]):
        build(args, name)

