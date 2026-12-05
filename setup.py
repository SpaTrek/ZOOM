from setuptools import setup
from pathlib import Path

requirements = (Path(__file__).parent / 'requirements.txt').read_text().splitlines()

setup(
    name="zoom",
    version="0.0.1",
    description='Python-based integrative framework for linking macroscopic and mesoscopic spatial brain phenotypes (SBPs) with microscopic molecular, cellular information',
    author='Shuyang Nie',
    author_email='Vengurn@gmail.com',
    url='https://github.com/SpaTrek/ZOOM',
    packages=['zoom'],
    install_requires=[line for line in requirements if line and not line.startswith('#')],
    python_requires='>=3.9',
    license='MIT',
)
