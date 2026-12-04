Installation Guide
==================

.. note::
   ``pip install .`` installs the Python dependencies in ``requirements.txt``,
   including abagen and neuromaps. The hdWGCNA launcher additionally requires
   an R environment and the external scripts described below. Atlas and
   transcriptomic data must be supplied separately.

Installation requirements
-------------------------

``zoom`` was developed and tested using Python 3.9. Backwards‑compatibility and forwards‑compatibility with 
other Python 3 versions are expected but not guaranteed. All Python package version dependencies are handled 
automatically if installing ``zoom`` via ``pip`` (as described below).

- `Python 3 <https://www.python.org/>`_

Python packages for data processing:

- `numpy <http://numpy.org/>`_
- `pandas <https://pandas.pydata.org/>`_
- `nibabel <http://nipy.org/nibabel>`_
- `scanpy <https://scanpy.readthedocs.io/en/stable/>`_
- `sklearn <https://scikit-learn.org/stable/>`_
- `scipy <https://scipy.org/>`_
- `statsmodels <https://www.statsmodels.org/stable/index.html>`_

Python packages for parallel computation:

- `joblib <https://joblib.readthedocs.io/en/stable/>`_
- `tqdm <https://tqdm.github.io/>`_

Dependencies
------------

In addition to the Python packages listed above, we also prepared several functions for the preprocessing 
of spatial brain phenotypes (SBPs) and single-cell RNA sequencing (scRNA-seq) dataset. If you hope to prepare 
anatomically comprehensive Allen Human Brain Atlas (AHBA) gene expression profile optimized for cortical 
samples, please install `abagen <https://abagen.readthedocs.io/en/stable/index.html>`_. Additionally, 
if you hope to preprocess SBPs and implement spatial permutation test, please also install 
`neuromaps <https://netneurolab.github.io/neuromaps/index.html>`_. We also provided python interface for 
running `hdWCNA <https://smorabit.github.io/hdWGCNA/>`_, if needed, please set up appropriate R environment 
following the guidance of `hdWCNA tutorial <https://smorabit.github.io/hdWGCNA/>`_.

Installation
------------


``zoom`` can be downloaded from `GitHub repository <https://github.com/SpaTrek/ZOOM>`_:

.. code-block:: bash

    $ conda create -n zoom_env python=3.9
    $ conda activate zoom_env
    $ git clone https://github.com/SpaTrek/ZOOM.git
    $ cd ZOOM

Install ``zoom``:

.. code-block:: bash

    $ pip install .


The Python R launcher no longer assumes an author-specific server directory.
Use ``run_hdWGCNA_py(R=None, ..., script_dir="/path/to/R/scripts")`` with Rscript
on PATH (or specify ``rscript="/path/to/Rscript"``). Set ``R="module-name"`` only
on systems that provide environment modules. ``ZOOM_R_SCRIPTS`` is an alternative
to ``script_dir``. The launcher needs ``Metacell.R``, ``run_hdWGCNA.R`` and
``ModulePreservation.R`` with the original command-line argument conventions.
These three scripts are not included in the repository; the analysis-specific
``paper/5.hdWGCNA/consensus_hdWGCNA.R`` is not a drop-in replacement. Missing
scripts and failed R stages now raise actionable errors. A complete packaged
hdWGCNA pipeline therefore still requires those external scripts and R dependencies.
