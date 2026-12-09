# Reference acquisition

Use the article's [Data Availability](https://www.nature.com/articles/s41592-026-03348-8#data-availability)
as the source registry. Inspect public metadata and existing local inputs before
downloading. Store downloads in a reusable cache, separate from result directories.

| Resource | Source | Use |
| --- | --- | --- |
| Cortical GSS reference & source data | [Figshare 34697061](https://doi.org/10.6084/m9.figshare.34697061) | `adata_ctx_gss.h5ad` (adult cortical scRNA-seq with precomputed GSS, ~21 GB), `sc_metadata.csv`, and `Single-cell-source-data.xlsx`; inspect live version/files before downloading |
| AHBA microarray | [Allen Human Brain Atlas](https://human.brain-map.org/) | Fetch/process regional expression and `DS` with `zoom.prepare.abagen_ctx` (including leave-one-donor-out via `exclude_donors`) |
| Donor-specific HCP-MMP images | [Figshare 6852911](https://doi.org/10.6084/m9.figshare.6852911) | Native donor HCP-MMP parcellations for AHBA processing; preserve donor-ID mappings |
| Adult cortical single-cell atlas | [UCSC adult cortex atlas](https://adult-ctx-meta-atlas.cells.ucsc.edu/) | Upstream RNA reference when rebuilding from raw counts instead of reusing `adata_ctx_gss.h5ad` |
| Surface templates and published brain maps | [neuromaps](https://netneurolab.github.io/neuromaps/) | Geometry, medial-wall masks and published neuroimaging maps (e.g., PET, MRI, fMRI, MEG) |
| ABC Atlas | [Allen ABC Atlas](https://knowledge.brain-map.org/abcatlas) | Additional reference/marker analyses when relevant to the requested question |

For standard adult human cortical analyses, download `adata_ctx_gss.h5ad` from
Figshare `34697061` (check disk space and pass `--max-bytes 22000000000` or
larger), obtain the target brain map and surface geometry from `neuromaps` (or
the user), and generate regional AHBA expression and `DS` with
`zoom.prepare.abagen_ctx` (using donor-specific HCP-MMP images from Figshare
`6852911` for the study's HCP-MMP workflow). Legacy `paper/` reproduction
scripts expect this file at `dataset_reannot/adult_ctx_gss.h5ad`.

Raw atlas downloads do not necessarily contain the study's reannotations,
integrated coordinates, GSS or donor metadata in identical form. Preserve the
actual labels and record differences when deriving a new reference. A public
original dataset is a preparation route, not evidence of an exact study cache.

## Figshare helper

Set `ZOOM_SKILL` to this skill directory. The helper uses Python's standard
library and makes no authenticated requests. First list the public files:

```bash
python "$ZOOM_SKILL/scripts/figshare_data.py" --article 34697061 --list
```

The JSON contains the article version, license, filenames, byte sizes, MD5
checksums and download URLs. Select exact filenames from that response. Pin the
listed version and choose a byte limit consistent with the user's resources:

```bash
python "$ZOOM_SKILL/scripts/figshare_data.py" \
  --article ARTICLE_ID --version VERSION --file 'EXACT_FILENAME' \
  --output-dir /path/to/reference_cache --max-bytes BYTE_LIMIT
```

`ARTICLE_ID`, `VERSION`, `EXACT_FILENAME` and `BYTE_LIMIT` are values to fill from
the metadata and analysis plan (for example, `adata_ctx_gss.h5ad` on article
`34697061` is ~20.95 GB, so set `--max-bytes` to at least `22000000000`).
Multiple `--file` arguments select multiple files. The helper verifies the
advertised size and MD5 (preferring `computed_md5` and falling back to
`supplied_md5` when Figshare leaves `computed_md5` empty on large uploads),
records a local SHA-256 and source metadata, and reuses valid cached files. It
does not overwrite a mismatched existing file, extract archives, or
automatically download every file. Failed transfers can be rerun; an incomplete
file is not treated as a valid cache.

Inspect archive member names and expanded sizes before extraction into a new
directory. Confirm the files required for the chosen route; a DOI alone is not
a verified file manifest. The paper's `data_manifest.json` also lists generated
and figure-specific inputs, so it is not an instruction to download every entry
for a new phenotype.

If metadata or file access returns an HTTP error, identify the endpoint/status.
One network's failure does not imply global unavailability. Try the DOI landing
page or another documented public source; ask for a local copy when necessary.
Do not guess file IDs, fabricate URLs/checksums, circumvent access restrictions,
or replace missing references with synthetic data for the final analysis.

## Rebuilding preparation inputs

Use `zoom.prepare.abagen_ctx` with matching atlas images and metadata. It exposes
donors, mirroring, tissue filters, normalization, probe selection and stability
thresholds. Preserve donor IDs when excluding donors. Its `return_details=True`
result records donor data, settings and the abagen report. The local
`fetch_atlas('HCP-MMP', image=..., info=...)` wrapper does not download donor images.

For RNA-only h5ad, follow the reference's preprocessing and annotation scheme,
then let `ZOOM_SC` compute missing GSS or call `zoom.sc_tool.compute_gss` explicitly.
Save the prepared h5ad to a new path. Full-reference GSS may take hours; respect
the user's runtime limit and report that prerequisite as pending when it cannot
finish within the requested budget. Preserve the source RNA for RNA-based
downstream analyses.

Fetch only the geometry and optional pathway libraries needed by the chosen
workflow. Record source URL/DOI, version, checksum, license and preparation
settings. Gene-set libraries must have a fixed name/version; do not silently use
an updated library under a historical analysis label.
