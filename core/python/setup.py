"""The platform tag, which pyproject.toml cannot express for a binary payload.

A wheel carrying a compiled engine is not "none-any": that tag says the contents
run anywhere, and an ELF does not. Declaring the platform here is the only way
to say it with a pure-Python build backend.
"""
from setuptools import setup

setup(
    # glibc 2.28 is the floor the engine is built against; see build_wheel.sh.
    options={"bdist_wheel": {"plat_name": "manylinux_2_34_x86_64"}},
)
