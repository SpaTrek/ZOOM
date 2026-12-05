.. _api_ref:

API Documents
=============

.. contents:: **List of modules**
   :local:

.. _ref_core:

:mod:`zoom.core` - Core Class
-----------------------------
.. automodule:: zoom.core
   :no-members:
   :no-inherited-members:

.. currentmodule:: zoom.core

.. autosummary::
   :template: class.rst
   :toctree: generated/

   ZOOM
   ZOOM_SC

.. _ref_data:

:mod:`zoom.data_loader` - Data Loader
-------------------------------------
.. automodule:: zoom.data_loader
   :no-members:
   :no-inherited-members:

.. currentmodule:: zoom.data_loader

.. autosummary::
   :template: function.rst
   :toctree: generated/

   load_df
   load_sc
   load_gii
   load_parc

.. _ref_prepare:

:mod:`zoom.prepare` - Prepare Input Data
----------------------------------------
.. automodule:: zoom.prepare
   :no-members:
   :no-inherited-members:

.. currentmodule:: zoom.prepare

.. autosummary::
   :template: function.rst
   :toctree: generated/

   fetch_atlas
   abagen_ctx
   process_SBP
   fetch_medial_wall
   generate_nulls

.. _ref_pls:

:mod:`zoom.pls_tool` - Imaging Transcriptomics
----------------------------------------------
.. automodule:: zoom.pls_tool
   :no-members:
   :no-inherited-members:

.. currentmodule:: zoom.pls_tool

.. autosummary::
   :template: function.rst
   :toctree: generated/

   get_Q2
   get_R2
   get_vip2
   optimal_component_eval
   run_component_eval
   model_eval
   pls_perm
   vip_perm
   boot_pls1
   pls1_perm

.. _ref_sc:

:mod:`zoom.sc_tool` - Single Cell Scoring
-----------------------------------------
.. automodule:: zoom.sc_tool
   :no-members:
   :no-inherited-members:

.. currentmodule:: zoom.sc_tool

.. autosummary::
   :template: function.rst
   :toctree: generated/

   preprocess
   rank_expression
   compute_gss
   select_ctrl
   score_cell_zoom
   group_bh
   downstream_DEG
   downstream_region_enrich
   gsea_perm