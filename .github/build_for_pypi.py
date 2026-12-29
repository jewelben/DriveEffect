"""Build the package for PyPI: python .github/build_for_pypi.py v0.3.0

On PyPI, the README is shown without the repository. So its links and its picture get full addresses, and the package is installed by its name.
"""
import re
import subprocess
import sys
import tomllib
from pathlib import Path

HOME = "https://github.com/jewelben/DriveEffect"


def for_pypi(text, tag):
    text = re.sub(r"(!\[[^\]]*\]\()(?!https?:|#)", rf"\g<1>https://raw.githubusercontent.com/jewelben/DriveEffect/{tag}/", text)
    text = re.sub(r"((?<!!)\[[^\]]*\]\()(?!https?:|#)", rf"\g<1>{HOME}/blob/{tag}/", text)
    text = re.sub(r"(\]\()#", rf"\g<1>{HOME}/blob/{tag}/README.md#", text)
    text = re.sub(r'"(driveeffect\[[a-z,]+\]) @ git\+' + HOME + '"', r'"\1"', text)
    return text.replace(f"git+{HOME}", "driveeffect")


if __name__ == "__main__":
    tag, readme = sys.argv[1], Path("README.md")
    version = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    if tag != f"v{version}":
        raise SystemExit(f"The release is called {tag}, but the package has the version {version}")
    original = readme.read_text(encoding="utf-8")
    try:
        readme.write_text(for_pypi(original, tag), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "build"], check=True)
    finally:
        readme.write_text(original, encoding="utf-8")
