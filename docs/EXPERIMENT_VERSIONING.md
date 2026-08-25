# WatermarkNN Experiment Versioning

This policy applies to codeword experiments and their retrospective archives.

1. After modifying code, add only files relevant to the experiment and run the relevant tests. Never use `git add .`; preserve unrelated user changes.
2. Before training, create a scoped Git commit and an annotated code tag. AutoDL must checkout that exact tag or commit before training.
3. After each stage, run `archive_codeword_experiment.py`. Commit the resulting summary/provenance files and create a separate result tag for that stage.
4. Do not commit datasets, checkpoints, logs, or PNGs. Record their paths, SHA-256 values, manifest hash, command, and source Git SHA in provenance.
5. Never rewrite an existing historical tag or commit. Artifact roots are immutable and the archive script refuses to overwrite them.

Recommended workflow:

```text
git add <scoped codeword files>
git commit -m "codeword: <method> implementation"
git tag -a codeword-<experiment>-code -m "Code snapshot before training"

# On AutoDL:
git checkout codeword-<experiment>-code
<run the training command>

python archive_codeword_experiment.py ...
git add artifacts/<experiment>_artifacts docs/EXPERIMENT_VERSIONING.md
git commit -m "archive: <experiment> stage results"
git tag -a codeword-<experiment>-stage<N> -m "Archived stage N result"
```

For retrospective archives, if historical checkpoint/ledger/evaluation inputs
do not contain a source Git SHA, provenance must say
`source_git_provenance=retrospective_unavailable`. The current checkout SHA
must never be substituted for an unrecorded historical source version.
