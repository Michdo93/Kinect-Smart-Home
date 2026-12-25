#!/usr/bin/env bash
# Python-Bindings für libfreenect in die AKTIVE venv bauen (Kapitel 3).
# Aufruf: source .venv/bin/activate && bash 03-installation/freenect_bauen.sh
set -euo pipefail
QUELLE="${FREENECT_SRC:-/tmp/libfreenect}"

if [ -z "${VIRTUAL_ENV:-}" ]; then
  echo "Keine venv aktiv – erst: source .venv/bin/activate" >&2
  exit 1
fi

if [ ! -d "$QUELLE" ]; then
  git clone --depth 1 https://github.com/OpenKinect/libfreenect.git "$QUELLE"
fi

# libfreenect selbst, falls das System sie nicht mitbringt
if ! pkg-config --exists libfreenect 2>/dev/null; then
  cmake -S "$QUELLE" -B "$QUELLE/build" -DBUILD_EXAMPLES=OFF -DBUILD_FAKENECT=OFF \
        -DBUILD_PYTHON3=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build "$QUELLE/build" -j"$(nproc)"
  sudo cmake --install "$QUELLE/build"
  sudo ldconfig
fi

cd "$QUELLE/wrappers/python"
# Cython 3 kennt Cython.Compiler.Main.Version nicht mehr: Abfrage ersetzen.
sed -i 's/^\(\s*\)from Cython.Compiler.Main import [Vv]ersion.*$/\1import Cython; version = Cython.__version__/' setup.py
sed -i 's/Cython\.Compiler\.Main\.[Vv]ersion\.version/Cython.__version__/g; s/Cython\.Compiler\.Main\.version/Cython.__version__/g' setup.py
pip install "cython<3.1" numpy setuptools wheel
pip install --no-build-isolation .

cd /
python3 - <<'PY'
import freenect
print("freenect OK:", freenect.__file__)
PY
