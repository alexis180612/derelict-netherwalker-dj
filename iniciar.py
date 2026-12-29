"""Use the current Python if ready, otherwise install into a local .venv."""
import operator
import os
import re
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
ENTORNO = BASE / ".venv"
LOCAL = ENTORNO / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
REQUISITOS = BASE / "requirements.txt"
TORCH = ("torch", "torchvision")


def requisitos():
    for linea in REQUISITOS.read_text(encoding="utf-8").splitlines():
        linea = linea.partition("#")[0].strip()
        if linea:
            yield re.fullmatch(r"([\w.-]+)(.+)", linea).groups()


def admite_cu128():
    """Fall back to CPU if the driver is outdated or the local query times out."""
    rutas = (Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32",
             Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI")
    for carpeta in rutas:
        programa = carpeta / "nvidia-smi.exe"
        if not programa.is_file():
            continue
        try:
            resultado = subprocess.run(
                [programa, "--query-gpu=driver_version,compute_cap", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=True, timeout=3)
        except (OSError, subprocess.SubprocessError, UnicodeError):
            continue
        for fila in resultado.stdout.splitlines():
            m = re.fullmatch(r"\s*(\d+)\.(\d+)\s*,\s*(\d+)\.(\d+)\s*", fila)
            if m:
                mayor, menor, gpu, revision = map(int, m.groups())
                # Conservative requirements for CUDA 12.8 Update 1 and Turing or newer.
                if (mayor, menor) >= (572, 61) and (gpu, revision) >= (7, 5):
                    return True
    return False


def variante_torch():
    if sys.platform != "win32":
        return ""
    opcion = os.getenv("DERELICT_TORCH", "auto").lower().strip()
    if opcion == "auto":
        return "cu128" if admite_cu128() else "cpu"
    if opcion in ("cu128", "cpu"):
        return opcion
    raise ValueError("Set DERELICT_TORCH to auto, cpu or cu128.")


def preparado(variante=None):
    """Handle local PyTorch build tags separately from pre-release versions."""
    from importlib.metadata import PackageNotFoundError, version

    if variante is None:
        variante = variante_torch()
    comparar = {"==": operator.eq, ">=": operator.ge, "<": operator.lt}
    for paquete, limites in requisitos():
        try:
            publica, _, local = version(paquete).partition("+")
            instalada = tuple(map(int, publica.split(".")))
        except (PackageNotFoundError, ValueError):
            return False
        if paquete in TORCH and variante and (local or "cpu") != variante:
            return False
        for limite in limites.split(","):
            signo, numero = re.fullmatch(r"(==|>=|<)([\d.]+)", limite).groups()
            if not comparar[signo](instalada, tuple(map(int, numero.split(".")))):
                return False
    return True


def elegir_python():
    variante = variante_torch()
    if preparado(variante):
        return sys.executable
    if LOCAL.is_file():
        prueba = "import iniciar, sys; raise SystemExit(not iniciar.preparado(sys.argv[1]))"
        if (Path(sys.executable) != LOCAL and
                subprocess.run([LOCAL, "-B", "-c", prueba, variante], cwd=BASE).returncode == 0):
            return LOCAL
    else:
        print("Creating the local environment in .venv…", flush=True)
        subprocess.run([sys.executable, "-m", "venv", ENTORNO], check=True)
    print("Installing dependencies in .venv. Internet access is required.", flush=True)
    pip = [LOCAL, "-I", "-m", "pip", "--isolated", "--require-virtualenv", "install",
           "--disable-pip-version-check", "--only-binary=:all:"]
    if variante:
        # Use a build tag to switch CPU and CUDA builds of the same release.
        paquetes = [f"{nombre}{limite}+{variante}" for nombre, limite in requisitos() if nombre in TORCH]
        print(f"PyTorch for Windows · {variante}", flush=True)
        subprocess.run([*pip, *paquetes, "--index-url", f"https://download.pytorch.org/whl/{variante}"],
                       check=True, cwd=BASE)
    subprocess.run([*pip, "-r", REQUISITOS], check=True, cwd=BASE)
    return LOCAL


def main():
    if not (3, 10) <= sys.version_info[:2] <= (3, 13):
        print("Use Python 3.10 through 3.13 to start Derelict DJ.", file=sys.stderr)
        return 1
    os.environ.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    try:
        python = elegir_python()
        return subprocess.run([python, "-X", "utf8", BASE / "app.py", *sys.argv[1:]],
                              cwd=BASE).returncode
    except subprocess.CalledProcessError:
        print("Could not set up .venv. Check your internet connection and folder permissions. "
              "Make sure Python includes venv and pip.", file=sys.stderr)
    except (ValueError, OSError) as exc:
        print(f"Could not start Derelict DJ. {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        return 130
    return 1


if __name__ == "__main__":
    sys.exit(main())
