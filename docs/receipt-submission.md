# Submitting Community Benchmark Receipts

Osiris Bench receipts are self-contained, hash-pinned run directories that can be verified offline without re-running the model.

## Submission Checklist

1. Run your benchmark with `osiris run ... --output-dir runs/<your-run-id>`.
2. Verify it locally:
   ```bash
   osiris verify runs/<your-run-id>
   ```
3. Ensure no private keys, internal URLs, or credentials appear in any JSON artifact.
4. Open a pull request adding your receipt directory under `receipts/<your-run-id>/`.
5. The `verify-receipts.yml` GitHub Actions workflow will automatically validate schema versions, dossier hashes, rubric SHA-256 digests, and postflight verdicts.
