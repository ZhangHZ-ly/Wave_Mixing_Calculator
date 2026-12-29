#!/usr/bin/env python3
"""
Copies the cas_qwm package into the site-packages of another Python environment, replacing an earlier copy.

Usage:
    python install_cas_qwm.py <env>                (environment directory, venv or conda, or its Python executable)
    python install_cas_qwm.py <env> --move         (also delete the source package of this project afterwards)
    python install_cas_qwm.py <env> --uninstall    (delete the copy in the environment)
"""
import argparse
import filecmp
import json
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGE = 'cas_qwm'
SRC = Path(__file__).resolve().parent / PACKAGE
MIN_PYTHON = (3, 10)
DEPENDENCIES = {'sympy': '1.14.0', 'numpy': '2.5.5', 'scipy': '1.18.1', 'sortedcontainers': '2.4.0'}

PROBE = """
import json, sys, sysconfig
from importlib.metadata import PackageNotFoundError, version
found = {}
for name in sys.argv[1:]:
    try:
        found[name] = version(name)
    except PackageNotFoundError:
        found[name] = None
print(json.dumps({'site': sysconfig.get_paths()['purelib'], 'python': sys.version_info[:3], 'found': found}))
"""


def find_python(env):
    if env.is_file():
        return env
    for rel in ('Scripts/python.exe', 'python.exe', 'bin/python', 'bin/python3'):
        if (env / rel).is_file():
            return env / rel
    sys.exit(f'[ERROR] No Python executable found in {env}')


def run(python, code, *args):
    # -I: ignore PYTHONPATH, the working directory and the user site-packages
    res = subprocess.run([str(python), '-I', '-c', code, *args], capture_output=True, text=True)
    if res.returncode:
        sys.exit(f'[ERROR] {python} failed:\n{res.stderr}')
    return res.stdout


def check_dest(dest):
    if dest.resolve() == SRC:
        sys.exit('[ERROR] The environment uses the source directory itself')
    if dest.is_symlink() or dest.exists() and not (dest / 'op_pattern').is_dir():
        sys.exit(f'[ERROR] {dest} is not a copy of this package; remove it by hand first')


def copy_package(site):
    """Copy next to the target first, so that a failed copy leaves the earlier version in place."""
    dest, new, old = site / PACKAGE, site / f'{PACKAGE}.new', site / f'{PACKAGE}.old'
    check_dest(dest)
    for p in (new, old):
        if p.exists():
            sys.exit(f'[ERROR] {p} is left from an interrupted run; check and remove it first')
    try:
        shutil.copytree(SRC, new, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    except BaseException:
        shutil.rmtree(new, ignore_errors=True)
        raise
    replaced = dest.exists()
    if replaced:
        dest.rename(old)
    new.rename(dest)
    if replaced:
        shutil.rmtree(old)
    return dest, replaced


def remove_dir(path):
    """Rename first: this fails as a whole, not halfway, if a file is in use."""
    tmp = path.with_name(f'{PACKAGE}.removed')
    path.rename(tmp)
    shutil.rmtree(tmp)
    print(f'[OK] Deleted {path}')


def remove_source(dest):
    files = [f.relative_to(SRC) for f in SRC.rglob('*') if f.is_file() and f.suffix != '.pyc']
    bad = [f for f in files if not (dest / f).is_file() or not filecmp.cmp(SRC / f, dest / f, shallow=False)]
    if bad:
        sys.exit(f'[ERROR] Source kept, the copy differs in: {", ".join(map(str, bad))}')
    remove_dir(SRC)


def uninstall(site):
    dest = site / PACKAGE
    if not dest.exists():
        sys.exit(f'[ERROR] {dest} does not exist')
    check_dest(dest)
    if not (SRC / '__init__.py').is_file():
        sys.exit(f'[ERROR] The project has no {PACKAGE}/ (moved?), so {dest} may be the only copy; '
                 'copy it back or delete it by hand')
    remove_dir(dest)


def main():
    parser = argparse.ArgumentParser(description=f'Copy {PACKAGE} into another Python environment.')
    parser.add_argument('env', type=Path, help='environment directory (venv or conda) or its Python executable')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--move', action='store_true', help='delete the source package once the copy is checked')
    mode.add_argument('--uninstall', action='store_true', help='delete the copy in the environment')
    args = parser.parse_args()
    # absolute(), not resolve(): bin/python of a venv is a link to the base Python
    python = find_python(args.env.expanduser().absolute())

    info = json.loads(run(python, PROBE, *DEPENDENCIES))
    if args.uninstall:
        return uninstall(Path(info['site']))
    if not (SRC / '__init__.py').is_file():
        sys.exit(f'[ERROR] No source package at {SRC}')
    if args.move and not info['found']['sympy']:
        sys.exit('[ERROR] --move needs SymPy in the environment, to check the copy before deleting the source')
    if tuple(info['python'][:2]) < MIN_PYTHON:
        sys.exit(f"[ERROR] {PACKAGE} needs Python {'.'.join(map(str, MIN_PYTHON))} or later")

    dest, replaced = copy_package(Path(info['site']))
    print(f"[OK] {'Replaced' if replaced else 'Installed'} {dest}")

    wanted = [f'{name}=={v}' for name, v in DEPENDENCIES.items() if info['found'][name] != v]
    for name, v in DEPENDENCIES.items():
        if info['found'][name] != v:
            print(f"[WARN] {name}: {info['found'][name] or 'not installed'} (developed with {v})")
    if wanted:
        print(f'  To match: "{python}" -m pip install {" ".join(wanted)}')

    if info['found']['sympy']:
        run(python, f'import {PACKAGE}; {PACKAGE}.PF, {PACKAGE}.OPF, {PACKAGE}.TWMSolver')
        print('[OK] Import check passed')
    if args.move:
        remove_source(dest)


if __name__ == '__main__':
    main()
