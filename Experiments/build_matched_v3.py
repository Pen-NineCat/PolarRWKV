"""Build a private v3 copy in LocalData. Run after vcvarsall.bat x64."""
import shutil
import subprocess
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[2]
SRC = WORK / "PRTS/PolarRWKV/v3"
ROOT = WORK / "LocalData/PolarRWKV/l8-matched-v3-probe"
DEST = ROOT / "v3"


def adapt(src):
    # Additional modes 6 and 7 are private to the four-step experiment.
    start = src.index("    if (mode == MODE_SPOT) {")
    src = src[:start] + """    if (mode == 6 || mode == 7) {
        float z = mode == 6 ? fabsf(u) : fmaxf(u, 0.f);
        int c = static_cast<int>(fminf(floorf(z), 4.f));
        event_out = c * 0.25f;
        code_out = c == 0 ? 0.f : (mode == 6 ? sign_fn(u) * (1 << (c-1))
                                              : (c == 1 ? 1.f : float(1 << c)));
        return;
    }
""" + src[start:]
    start = src.index("    if (mode == MODE_SPOT || mode == MODE_POT)")
    return src[:start] + """    if (mode == 6 || mode == 7) {
        float z = mode == 6 ? fabsf(u) : u;
        int nearest = static_cast<int>(fminf(fmaxf(nearbyintf(z), 1.f), 4.f));
        float gs = 0.f, ge = 0.f;
        for (int m = is_tri ? nearest : 1; m <= (is_tri ? nearest : 4); ++m) {
            float peak = pos_kernel(z - float(m), surr, alpha);
            float jump = mode == 6 ? (m <= 2 ? 1.f : float(1 << (m-2)))
                                   : (m == 2 ? 3.f : float(1 << (m-1)));
            gs += peak * jump;
            ge += peak;
        }
        gs_out = gs;
        ge_out = ge * 0.25f * (mode == 6 ? sign_fn(u) : 1.f);
        return;
    }
""" + src[start:]


if __name__ == "__main__":
    shutil.copytree(SRC, DEST, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("build", "__pycache__", "*.pyd", "*.so"))
    cu = DEST / "csrc/quantizer_cuda.cu"
    cu.write_text(adapt(cu.read_text(encoding="utf8")), encoding="utf8")
    subprocess.run([sys.executable, str(DEST / "setup_ext.py"), "--quiet"], check=True)
