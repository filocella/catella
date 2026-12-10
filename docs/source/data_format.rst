Input and Output Data Formats
===============================

This page documents the file formats ``catella`` reads (raw methylation
footprinting data) and writes (HDF5-backed experiment and simulation
results). It is a reference page; for a walkthrough of how these files
are produced and consumed in practice, see the tutorials.

Input data
-----------

Chromosome-size file
~~~~~~~~~~~~~~~~~~~~~~

A tab-separated file with two columns, ``chrom`` and ``length`` (bp).
A header row matching ``chrom\tlength`` exactly is optional; if the
first line does not match, the file is read headerless and the two
columns are assigned positionally. Chromosome names must be unique.

Example (``segments.size``)::

   chrom	length
   601	11110
   R1	11220
   R2	11220   

This file is required by ``load_raw`` (and the ``catella load_raw``
CLI command), and every ``chrom`` referenced in the methylation call
files must appear here (rows for chromosomes absent from this file are
silently dropped).

Methylation call files (ModKit output)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``load_raw`` takes one required file (``test_file``) and two optional
control files (``unmeth_file``, ``meth_file``, see
:ref:`data-format-model-params`). Each is a tab-delimited text file,
optionally gzip-compressed, produced by ``modkit extract full``, e.g.:

.. code-block:: bash

   modkit extract full --motif A 0 --motif CG 0 --motif GC 1 \
       --mapped --ref genome.fa input.bam - | awk '$14 != "-"'

The awk command at the end is optional: ``load_raw`` itself drops
canonical-base rows (``mod_code`` of ``-``, i.e. no methylation signal)
when reading the file, so piping through awk is only useful to shrink
the file beforehand. Molecules left without a call (only canonical
rows, or, with ``mtase``, no call of its mod codes at its sites) are
dropped too, before ``max_nmol`` sampling, so the result is the same
with or without awk. Keep ModKit's header row (do not pass
``--no-header``) unless you supply ``colidx`` to select columns
positionally. Only six of ModKit's output columns are read:

.. list-table::
   :header-rows: 1
   :widths: 18 18 12 52

   * - ModKit column
     - catella name
     - dtype
     - Meaning
   * - ``read_id``
     - ``mol_id``
     - string
     - Read/molecule identifier.
   * - ``ref_position``
     - ``upos``
     - int64
     - 0-based aligned reference position.
   * - ``chrom``
     - ``chrom``
     - string
     - Aligned contig/segment name; must match the chromosome-size
       file.
   * - ``ref_mod_strand``
     - ``strand``
     - string
     - Strand of the reference carrying the modified base: ``+``,
       ``-``, or ``.`` (unmapped). Used if the header has it, as
       PacBio reads can carry calls on the strand opposite the read.
   * - ``ref_strand``
     - ``strand``
     - string
     - Strand the read aligns to; used as the call strand only if
       ``ref_mod_strand`` is absent (equal for nanopore simplex
       reads).
   * - ``mod_qual``
     - ``mod_qual``
     - float64
     - Modification-call confidence score; this is :math:`q_x` in the
       :doc:`model` page.
   * - ``mod_code``
     - ``mod_code``
     - string
     - Base-modification code from the MM tag (e.g. ``a`` for 6mA,
       ``m`` for 5mC). Rows with a canonical call (``-``) are dropped
       by ``load_raw`` and never stored, as are molecules left without
       a call.

If ``colidx`` is given (a list of six integers: ``read_id``,
``ref_position``, ``chrom``, the strand column, ``mod_qual``,
``mod_code``), the file is assumed headerless and those column indices
are used instead of ModKit's column names. Point the strand index at
the column holding each call's strand (``ref_mod_strand``) if the
reads have calls on both strands.

.. note::

   ModKit can emit both 5mC (``m``) and 5hmC (``h``) rows for the same
   cytosine (e.g., with 5mC_5hmC models). With ``mtase`` given,
   ``load_raw`` drops the 5hmC calls with a warning, or, with
   ``count_5hmc=True``, adds them to the 5mC probability of the same
   base. Without ``mtase``, no call is dropped for its mod code, so
   filter one of them out beforehand, e.g., with ``awk '$14 != "h"'``.

``unmeth_file`` and ``meth_file`` (when given) must cover exactly the
same set of chromosomes as ``test_file``, or ``load_raw`` raises
``ValueError``. If both ``mtase`` and ``fasta_file`` are given, rows
are additionally filtered for strand/reference-base consistency with
the requested methyltransferase context(s): a call is kept only if its
position is a site on its own ``strand``.

Each molecule gets a strand label from its kept calls: ``+`` or ``-``
if they are all on that strand, ``b`` if they are on both strands
(e.g. PacBio Fiber-seq or nanopore duplex), and ``.`` if none is
mapped. A ``b`` molecule reads the sites of both strands in dropout,
``qc`` and the probability models. ``norm_by_strand=True`` and
``balance_strand=True`` need single-strand molecules and raise
``ValueError`` if any molecule is ``b``.

Reference FASTA
~~~~~~~~~~~~~~~~~

A multi-chromosome FASTA file (``fasta_file``), with one record per
chromosome. Each record's id must match a ``chrom`` in the chromosome-size
file, and its sequence length must exactly equal that chromosome's ``length``
(``ValueError`` otherwise). Read via ``pyfaidx``, so a ``.fai`` index
is expected alongside it (built automatically if missing).

``fasta_file`` is optional for ``load_raw``/``compute_empirical_prob``,
but required by ``compute_model_prob``, which needs sequence context
to classify assayable sites into methylation channels.

.. _data-format-model-params:

Methyltransferase (``mtase``) channels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``mtase`` is not a file but a parameter constraining how calls are
parsed: one or more of ``"A"`` (any-context adenine, e.g. EcoGII m6A),
``"CG"`` (CpG, e.g. M.SssI), or ``"GC"`` (GpC, e.g. M.CviPI). These
correspond to the assayable-site channels A/HCG/GCH/GCG described in
the :doc:`model` page. For in vitro data with a single C mtase
(``"GC"`` or ``"CG"`` but not both), ``compute_model_prob`` can instead
pool the C channels via ``channels``: ``"GC"`` merges GCH and GCG, and
``"CG"`` merges HCG and GCG.

Simulation settings file
~~~~~~~~~~~~~~~~~~~~~~~~~~

``catella run`` (and the ``SimSettings`` API) takes a settings file in
JSON or YAML, a flat mapping whose keys must match ``SimSettings``
fields exactly (unknown keys raise ``TypeError``):

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Field
     - Type
     - Description
   * - ``lnuc``
     - int
     - Base pairs occupied by one bound nucleosome (e.g. 147); should
       equal the ``lnuc`` used for the probabilities. Named ``nucbp``
       in older files (still read).
   * - ``llink``
     - int or mapping
     - Soft minimum linker DNA length (bp) between nucleosomes, enforced by
       a repulsion of strength ``elink`` for shorter linkers. Either one value
       for all regions or a mapping of region to value.
   * - ``elink``
     - float
     - Energy scale (:math:`k_BT`) of the linker repulsion potential.
       Optional, default 1.
   * - ``mu``
     - float
     - Chemical potential (:math:`k_BT`); energy gained per bound
       nucleosome.
   * - ``start_temp``
     - float
     - Annealing start temperature.
   * - ``end_temp``
     - float
     - Annealing end temperature (must be at most ``start_temp``).
   * - ``cool_option``
     - str
     - ``"linear"``, ``"geometric"``, or ``"constant"``.
   * - ``nsweep``
     - int
     - Number of Monte Carlo sweeps.
   * - ``print_freq``
     - int
     - Sweep interval at which frames are recorded.
   * - ``emax``
     - float
     - Maximum methylation energy cost (:math:`k_BT`); energies are clamped
       to ``[-emax, emax]``. Optional, default 200, which only guards
       against infinite energies from the model route. Set it explicitly
       with the empirical route, where it sets the energy scale.

Methylation probability array
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The array passed to ``catella.run`` as ``meth_prob`` (or read from
``exp_data.analysis[region]["meth_prob"]`` when using the CLI) is a
NumPy array (single region) or a mapping of region name to
array/DataFrame, of shape ``(n_molecules, nbp)``, with values in
``[0, 1]``. As throughout catella, the coordinate convention is
left-aligned: a footprint or window's position is its leftmost bp.

Output data
------------

Storage primitives
~~~~~~~~~~~~~~~~~~~~

All HDF5 output builds on three primitives:

``H5Array``
   A dense 2D numeric matrix (default dtype ``float64``, gzip+shuffle
   compressed), stored directly as a dataset at its key's path (not a
   sub-group), with optional sibling datasets ``<name>__index`` and
   ``<name>__columns`` for row/column labels (defaulting to a plain
   range index if absent). Used for large per-molecule, per-position
   matrices such as ``meth_prob`` and ``occup``.

NumPy array
   An array of any shape (at least 1-D) with a bool, numeric or str
   dtype, stored directly as a dataset at its key's path with
   attributes ``kind="ndarray"`` and ``dtype`` (the NumPy dtype string,
   e.g. ``<f8`` or ``<U5``), so it reads back with the same dtype.
   Numeric, bool and bytes arrays are gzip+shuffle compressed; unicode
   arrays are stored as variable-length UTF-8 strings. Used for
   user-defined results.

``DataFrame`` / ``save_df``
   A small tabular result, stored under its own HDF5 sub-group with
   ``_column_order`` (the original column order), a ``num_values``
   dataset (numeric columns stacked, using whatever dtype they share,
   e.g. ``float64`` or ``int8``) with parallel ``num_names``, and one
   ``str_<colname>`` dataset per non-numeric column. Used for
   one-row-per-position or one-row-per-molecule summaries such as
   ``<name>_theta`` or ``mean_nnuc``.

Experiment HDF5 file (``analysis.h5``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Written by ``MethPrintExperiment.save()`` (or the ``catella
load_raw``/``compute_*_prob`` CLI commands via ``--out_file``). Four
top-level attributes, ``catella_type`` (``"MethPrintExperiment"``; read
by ``catella.load`` and ``catella view`` to tell the file type),
``mtase`` (comma-joined channel labels), ``wrap``
(bool), and ``strand_source`` (the input column the call strand was
read from: ``ref_mod_strand``, ``ref_strand``, ``colidx``, or
``mixed`` if the input files differ), plus:

.. code-block:: text

   /raw_data/<region>/metadata     group; attrs: chrom (the region
                                    name), nbp, ref_chrom, ref_start,
                                    ref_end, ref_strand; optional
                                    "refseq" dataset (str)
   /raw_data/<region>/data/
       test_mol_id                 string dataset, one entry per
                                    test-channel molecule
       test_data                   save_df sub-group: columns
                                    mol_index, pos, strand, mod_qual,
                                    mod_code
       test_mol_start, test_mol_end  optional int64, read extent per
                                    molecule
       test_gaps, test_gap_offset  optional int64, internal gaps
                                    (n_gap, 2) and per-molecule offsets
       test_mol_strand             optional bytes, strand label per
                                    molecule (+, -, b, .)
       unmeth_*, meth_*             same datasets, optional
   /analysis/<region>/<key>         H5Array or NumPy dataset, or
                                    save_df sub-group
   /global_analysis/<key>           H5Array or NumPy dataset, or
                                    save_df sub-group
   /subsets/<region>/<source>_<name>  bool dataset, one entry per
                                    molecule of <source>; True if kept

Subsets (``exp.subsets[region]``, e.g. ``test_kept`` from
``filter_dropout``) flag which molecules to keep; pass
``subset=<name>`` to downstream steps to apply them.

``save(exp_file, subset=<name>, regions=[...])`` (either or both)
writes a new file holding only the molecules the subset keeps
(``mol_index`` renumbered) of the given regions, with empty
``analysis``, ``global_analysis`` and ``subsets`` groups and three
more top-level attributes:``filtered_from`` (the source file, or ``""``),
``filter_subset`` (the subset name, or ``""``), and ``filter_counts``
(JSON, ``{region: {source: [nkept, nmol]}}`` over the saved regions;
a control left out has ``nkept`` 0).

Raw per-source tables (``test_data``/``meth_data``/``unmeth_data``)
have columns ``mol_index`` (row position in ``*_mol_id``), ``pos``
(bp position, folded if ``wrap``), ``strand`` (the call's strand),
``mod_qual`` (the confidence score :math:`q_x`), and ``mod_code``. In
Python, each source is a ``SourceData`` (``exp.raw[region].test``,
``.unmeth``, ``.meth``, or ``exp.raw[region].sources[name]``) with
``mol_id``, ``data``, ``mol_start``, ``mol_end``, ``gaps``,
``gap_offset`` and ``mol_strand``. Without ``mol_strand``, the
molecule labels are derived from the rows' strands by the same rule.

Common ``analysis[region]`` keys produced by the processing pipeline:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Contents
   * - ``test_smoothed``, ``meth_smoothed``, ``unmeth_smoothed``
     - Rolling-window-averaged raw signal, ``(n_mol, nbp)``
       ``H5Array``, left-aligned with the trailing edge filled per
       ``fill_edge``.
   * - ``meth_prob`` (or a user-chosen ``prob_name``)
     - Final normalized methylation probability matrix, ``(n_mol,
       nbp)``, values in ``[0, 1]`` (``NaN`` at un-computable trailing
       positions or rows dropped by ``subset``).
   * - ``<prob_name>_theta``
     - DataFrame, one row per bp position: ``pos`` (integer, the
       column index of the probability matrix; the folded coordinate
       for wrapped fibers), ``channel`` (``A``, ``GCH``, ``HCG``,
       ``GCG``, the merged ``GC`` or ``CG`` if selected, or ``none``
       without an assayable context),
       ``theta_prot``, ``theta_acc``, ``informative`` (or, with
       ``norm_by_strand=True``, the last three split into
       ``_pos``/``_neg`` variants) — the calibrated per-position
       protected/accessible call rates used by ``compute_model_prob``.
       The rates are ``NaN`` at positions without an assayable
       context; ``theta[theta.channel != "none"]`` or
       ``theta.dropna()`` gives the compact table.
   * - ``<data_name>_linkage``
     - Linkage matrix from ``sort_by_linkage``; plots take it as
       ``link_mat`` to order their rows.

Common ``global_analysis`` keys:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Contents
   * - ``<smoothed_name>_params``
     - DataFrame (1 row): ``lwin`` (``lnuc`` in older files),
       ``nan_method``, ``fill_edge``,
       ``subset``.
   * - ``<prob_name>_eta``
     - DataFrame (1 row): ``eta_<channel>`` per selected channel
       (e.g. ``eta_A``, ``eta_GCH``, ``eta_HCG``, ``eta_GCG``, or
       ``eta_GC``/``eta_CG`` when merged) — per-channel crosstalk
       correction factors (``compute_model_prob`` only).
   * - ``<prob_name>_rho`` (if ``store_rho=True``)
     - DataFrame: ``lag``, ``rho_<channel>`` per auto-estimated
       channel.
   * - ``<prob_name>_params``
     - DataFrame (1 row) recording every ``compute_model_prob`` kwarg
       (``q_thres`` (nan when unset), ``channels`` (comma-joined
       selected channel names), ``eta_max_lag``, ``nu`` and
       ``rho_leak`` (nan when fitted), ``min_rel_contrast``,
       ``lnuc``, ``lbin``, ``max_iters``, ``tol``, ``fill_edge``, ``norm_by_strand``,
       ``subset``).
   * - ``<prob_name>_calib``
     - DataFrame, one row per region (and, if ``norm_by_strand``,
       per strand, adding a ``strand`` column): ``region``,
       ``has_controls``, ``frac_informative_<channel>`` per channel,
       and, for an EM fit, also ``iters``, ``log_likelihood``,
       ``frac_protected``, and per channel
       ``theta_prot_<channel>``/``theta_acc_<channel>`` (no controls)
       or ``tau_<channel>``/``kappa_<channel>``/``rho_<channel>``
       (controls, when ``rho_leak`` is not given), and the channel
       selection ``bic_margin_<channel>`` (BIC margin of two states
       over one; the channel is kept if positive) and
       ``rel_contrast_<channel>`` (kept if at least
       ``min_rel_contrast``). With controls, also
       ``mean_rate_<control>_<channel>``, the control's depth-weighted
       mean call rate that each position's rate is shrunk toward
       (:math:`m` in the model), and, when ``nu`` is not given,
       ``nu_<control>_<channel>``, the fitted shrinkage strength; for
       ``<control>`` ``meth`` and ``unmeth``.

Simulation output
~~~~~~~~~~~~~~~~~~~

A simulation run (``catella.run``, ``SimManager``) writes a directory
that must not already exist:

.. code-block:: text

   out_dir/
     <dataset_name>.h5     default "results.h5"; dataset metadata
                            and analysis (see below)
     raw_data/              one HDF5 file per (region, molecule, run),
                             sharded into subdirectories of 100
                             molecules each

Each per-run raw file (``SimData``, written by ``SimManager``) has:

.. code-block:: text

   /params   group (attrs only): lnuc, nbp, llink, elink, mu, seed
             (lnuc is nucbp in older files)
   /data     group
       time              1D array, recorded sweep/time points
       energy            1D float array, total energy at each point
       temp              1D float array, temperature at each point
       position_flat     1D array, concatenated nucleosome start
                          positions across all recorded frames
       position_offset   1D int array (len(time) + 1), CSR-style
                          offsets into position_flat delimiting each
                          frame's nucleosome list

Which of ``energy``/``position_flat``+``position_offset``/``temp`` are
actually written is controlled by ``out_type`` (``"energy"``,
``"position"``, ``"temp"``, or ``"all"``); missing ones load as
``np.nan``.

The dataset-level file (``<dataset_name>.h5``, default
``results.h5``, written by ``SimDataset.save``):

.. code-block:: text

   /         attrs: catella_type ("SimDataset"; read by catella.load and
             catella view to tell the file type)
   /metadata
       attrs: raw_dir, nsim (always); out_type, seed (optional);
              occupy_read_ends (bool; True if absent)
       chroms              string dataset, region names
       nmol                int array, molecules per region
       nbp                 int array, bp length per region
       settings/           group; attrs = every SimSettings field
       edata/<region>      (optional, store_edata=True) gzip dataset,
                            (n_mol, nbp), data energy of each
                            molecule (named eseq/ in older files)
       seed_table/<region> (optional) uint32 array, (nmol, nsim),
                            per-(molecule, run) seed for reproducing
                            an individual run
       spanned/<region>    (optional) int64 gzip dataset, (n, 2),
                            half-open intervals of the bp each
                            molecule spans (in the span, outside gaps
                            of at least lnuc), grouped by molecule;
                            absent if every molecule with data is
                            spanned everywhere
       spanned_offset/<region>
                           (optional) int64, nmol + 1; the intervals
                            of molecule i are rows offset[i] to
                            offset[i + 1] of spanned/<region>
   /analysis/<region>/<key>  H5Array, NumPy array or DataFrame entry
   /global_analysis/<key>    H5Array, NumPy array or DataFrame entry
   /subsets/<region>/test_<name>
                             bool dataset, one entry per molecule;
                              True if kept

Subsets (``dataset.subsets[region]``) are not copied from the
experiment by ``run``; set them directly, e.g. from ``exp.subsets``.

Common ``analysis[region]`` keys produced by ``catella.compute_occup``:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Contents
   * - ``occup`` (default name)
     - ``H5Array`` float64, ``(n_mol, nbp)``: fraction of ``nsim``
       runs where a base pair is nucleosome-occupied at the analyzed
       time point (the final frame by default). Molecules with no
       simulation file on disk are all-``NaN`` rows.
   * - ``mean_nnuc`` (default name)
     - DataFrame, one row per molecule: mean number of bound
       nucleosomes across ``nsim`` runs at the analyzed time.
   * - ``<...>_linkage``
     - Linkage matrix from ``sort_by_linkage``; plots take it as
       ``link_mat`` to order their rows.
   * - ``linker_hist`` (default name)
     - ``H5Array`` float64, ``(n_mol, lmax + 2)``, from
       ``compute_linker_hist``: expected number of linkers of each
       length (columns ``"0"`` to ``str(lmax)``) and longer than
       ``lmax`` (column ``"tail"``) per molecule; not normalized.
       Molecules with no data are all-``NaN`` rows.
   * - ``linker_hist_settings``
     - One-row DataFrame: ``lmax`` and the window ``xlo``, ``xhi`` in
       which linkers were counted, and the ``llink`` of the region.
   * - ``<name>_position_flat``, ``<name>_position_offset``,
       ``<name>_energy``
     - One configuration per molecule from ``compute_config`` (read
       with ``extract_config``); molecules with no data have no
       positions and ``NaN`` energy.

Canonical project layout
~~~~~~~~~~~~~~~~~~~~~~~~~~

The tutorials and CLI establish this directory convention for a
project combining an experiment and its simulations:

.. code-block:: text

   <project>/
     experiment/
       raw_data/
         segments.size          chromosome-size file
         segments.fa(.fai)      reference fasta
         chromatin.tsv.gz       test_file
         methylated.tsv.gz      meth_file (control)
         unmethylated.tsv.gz    unmeth_file (control)
       analysis.h5              MethPrintExperiment.save() output
     simulation/
       results.h5                SimDataset output (default name)
       raw_data/                  per-run SimData files (sharded)

``MethPrintExperiment.save``/``SimDataset.save`` (and their CLI
wrappers) support ``--out_file``: omit it to update the source file in
place, or give a path to write elsewhere. Saving in place relinks
analysis arrays already stored in the file instead of copying them.
