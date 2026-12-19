"""Opt-in extractive stand-in for the interview when no LLM is available."""

import json


class ProcedurePreview:
    """Return the top retrieved SOP's procedure paragraph, without inference."""

    def generate(self, system: str, user: str) -> str:
        best = json.loads(user)["evidence"][0]
        if best["source_filename"] != "Apparel-QC-SOP.pdf":
            return '{"excerpts":[]}'

        # The bundled SOP has a labelled summary followed by numbered checks.
        _, _, body = best["text"].partition("Procedure.\n")
        paragraph, marker, _ = body.partition("\n1\n")
        if not marker:
            return '{"excerpts":[]}'
        return json.dumps({"excerpts": [{"id": best["id"], "text": paragraph}]})
