import sys
import subprocess


def test_download_and_run():
    """Run the download_and_test script and assert it exits successfully and emits a generation line."""
    p = subprocess.run([sys.executable, "scripts/download_and_test.py"], capture_output=True, text=True)
    print("STDOUT:\n", p.stdout)
    print("STDERR:\n", p.stderr)
    assert p.returncode == 0, "Script did not exit cleanly"
    assert "Generation result:" in p.stdout, "No generation output detected"
