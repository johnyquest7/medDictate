#!/usr/bin/env python3
"""Verify real Hugging Face access to the gated google/medasr repository.

Unlike huggingface_hub.model_info('google/medasr') (which returns HTTP 200 public
metadata even when unauthenticated), auth_check('google/medasr') queries the
/auth-check endpoint and verifies both authentication and gated-repo approval.

Exit codes:
    0  - Ready (model already cached locally or auth_check succeeded)
    10 - Not logged in to Hugging Face (HTTP 401)
    11 - Logged in, but terms not yet accepted at https://huggingface.co/google/medasr (HTTP 403)
    12 - Network or unexpected error
"""
import sys

MODEL_ID = "google/medasr"
REQUIRED_CACHE_FILES = ("config.json", "model.safetensors", "lm_6.kenlm", "test_audio.wav")


def _is_cached_locally():
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:
        return False
    for fname in REQUIRED_CACHE_FILES:
        res = try_to_load_from_cache(MODEL_ID, fname)
        if not isinstance(res, str):
            return False
    return True


def main():
    from huggingface_hub import auth_check, whoami
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    if "--require-online" not in sys.argv and _is_cached_locally():
        print("CACHED")
        return 0

    try:
        auth_check(MODEL_ID)
        print("OK")
        return 0
    except GatedRepoError as e:
        code = getattr(getattr(e, "response", None), "status_code", None)
        if code == 403:
            user = ""
            try:
                info = whoami()
                user = info.get("name") or ""
            except Exception:
                pass
            print(f"TERMS_REQUIRED:{user}" if user else "TERMS_REQUIRED")
            return 11
        print("NOT_LOGGED_IN")
        return 10
    except HfHubHTTPError as e:
        code = getattr(getattr(e, "response", None), "status_code", None)
        if code == 401:
            print("NOT_LOGGED_IN")
            return 10
        if code == 403:
            print("TERMS_REQUIRED")
            return 11
        print(f"ERROR:{e}")
        return 12
    except Exception as e:  # noqa: BLE001
        print(f"ERROR:{e}")
        return 12


if __name__ == "__main__":
    sys.exit(main())
