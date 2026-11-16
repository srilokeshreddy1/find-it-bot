from setuptools import find_packages, setup

setup(
    name="findit_core",
    version="0.1.0",
    description="Simulator-independent core of Find-It Bot: perception, mapping, scene graph, reasoning, exploration.",
    packages=find_packages(exclude=["tests"]),
    install_requires=["numpy"],
    python_requires=">=3.10",
)
