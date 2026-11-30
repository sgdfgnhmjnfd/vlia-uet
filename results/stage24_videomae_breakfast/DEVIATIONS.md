# Stage 24c deviations

1. Script line 86: transformers 5.20.2 builds VideoMAE `key` without a bias (`att.key.bias is None`), so `att.key.bias.zero_()` crashed. Changed to zero it only if it exists (`(att.key.bias.zero_() if att.key.bias is not None else None)`). No change in behaviour: the key bias is absent, i.e. already zero. Script sha256 is therefore 25a8bf80f8aef7ce164d70064b5c9cf91b8fcf5d7d79c11bc125cd7a8feb5fcd, not 906c380b... (verbatim copy matched 906c380b before this fix).
2. Model cached in /data/hf_cache (HF_HOME set in the user's profile), not ~/.cache/huggingface.
3. Python = ~/vlia-nha/.venv/bin/python (same as Stage 23b); run under nice -n 10 and systemd-inhibit (sleep/lid/shutdown), as Stage 23b.
