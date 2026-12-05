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
    entry_points={'console_scripts': ['zoom=zoom.cli:main']},
    install_requires=[line for line in requirements if line and not line.startswith('#')],
    extras_require={
        'spatial': ['brainsmash>=0.11,<0.12', 'brainspace>=0.1.10,<0.2'],
        'eigenstrapping': ['eigenstrapping==0.1', 'numpy<2', 'scipy<1.14', 'lapy>=1.0.1,<2', 'netneurotools>=0.2.4,<0.3'],
    },
    python_requires='>=3.9',
    license='MIT',
)
