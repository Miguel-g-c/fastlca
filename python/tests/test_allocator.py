"""`tune_allocator`: glibc's malloc settings change only when the caller asks."""

import platform
import subprocess
import sys

import pytest

import fastlca

GLIBC = sys.platform == "linux" and platform.libc_ver()[0] == "glibc"


def test_tune_allocator_says_whether_it_applied_the_settings_and_can_be_called_again():
    # applied on Linux with glibc only (macOS, Windows and musl have nothing to set)
    assert fastlca.tune_allocator() is GLIBC
    assert fastlca.tune_allocator() is GLIBC


# Whether glibc serves a block of 16 MB from its heap or with its own mmap: mallinfo2's
# count of mapped blocks goes up by one for a mapped block. glibc maps such a block
# unless its mmap threshold was raised above 16 MB, which tune_allocator does (to 32 MB).
# glibc's threshold also rises by itself when a mapped block is freed, but a new process
# that only imported the module freed none that large.
MAPPED = """
import ctypes, sys
import fastlca
if sys.argv[1] == "tune":
    fastlca.tune_allocator()
class Mallinfo2(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]
libc = ctypes.CDLL(None)
libc.mallinfo2.restype = Mallinfo2
libc.malloc.restype = ctypes.c_void_p
libc.malloc.argtypes = [ctypes.c_size_t]
libc.free.argtypes = [ctypes.c_void_p]
before = libc.mallinfo2().hblks
block = libc.malloc(16 << 20)
print(libc.mallinfo2().hblks - before)
libc.free(block)
"""


def mapped_blocks(how):
    out = subprocess.run(
        [sys.executable, "-c", MAPPED, how], capture_output=True, text=True, check=True
    )
    return int(out.stdout)


@pytest.mark.skipif(not GLIBC, reason="glibc's malloc settings exist on Linux with glibc only")
def test_importing_the_module_leaves_glibc_malloc_as_it_is():
    import ctypes

    if not hasattr(ctypes.CDLL(None), "mallinfo2"):
        pytest.skip("the probe reads mallinfo2, which glibc has from 2.33")
    assert mapped_blocks("import") == 1, "a 16 MB block came from the heap: the import tuned malloc"
    # the probe sees the setting when it is made
    assert mapped_blocks("tune") == 0
