"""ChestVision loopback-only presentation application."""
import argparse
import json
import os
import re

from core.contracts import ROOT
from core.demo_assets import RUNS, UPLOADS


def local_template():
    """Disable the hosted iframe helper and external font hints in this app only."""
    from gradio.routes import templates
    from jinja2 import ChoiceLoader, DictLoader

    env = templates.env
    name = "frontend/index.html"
    source, _, _ = env.loader.get_source(env, name)
    source = re.sub(r'<link\b[^>]*href="https://[^"]+"[^>]*>', "", source)
    source = re.sub(r'<script\b[^>]*src="https://[^"]+"[^>]*>\s*</script>', "", source)
    # Gradio 5.42 chooses built-in widget translations from navigator.language.
    source = source.replace("<head>", """<head><script>
    Object.defineProperty(navigator, "language", {value:"en-US", configurable:true});
    const match = window.matchMedia.bind(window);
    window.matchMedia = query => query.includes("prefers-color-scheme") ? match("not all") : match(query);
    document.documentElement.style.colorScheme = "light";
    </script>""", 1)
    env.loader = ChoiceLoader([DictLoader({name: source}), env.loader])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open", action="store_true", help="Open the loopback URL in your browser.")
    parser.add_argument("--preflight", action="store_true", help="Verify dependencies and local study assets.")
    parser.add_argument("--offline", action="store_true", help="Reject external Python DNS and socket connections.")
    args = parser.parse_args()
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    os.environ["GRADIO_TEMP_DIR"] = str(UPLOADS)
    os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
    if args.offline:
        os.environ["CHESTVISION_OFFLINE"] = "1"
        from core.loopback_only import guard
        guard()
    from core.demo_assets import readiness
    preflight = readiness()
    device = ("cuda" if preflight["cuda"] else "cpu") if args.device == "auto" else args.device
    print(json.dumps({**preflight, "selected_device": device}, indent=2), flush=True)
    ready = all(status == "Verified" for status in preflight["models"].values())
    if args.preflight:
        return int(not ready or not all(preflight["examples"].values())
                   or device == "cuda" and not preflight["cuda"])
    from ui.layout import build

    local_template()
    RUNS.mkdir(parents=True, exist_ok=True)
    UPLOADS.mkdir(parents=True, exist_ok=True)
    blocked = [ROOT / name for name in ("models", "assets", "references", "third_party", "docs", ".git", ".venv", ".python")]
    build(preflight, device).queue(default_concurrency_limit=1, max_size=8).launch(
        server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=args.open,
        show_api=False, allowed_paths=[str(RUNS)], blocked_paths=[str(path) for path in blocked],
        max_file_size="48mb",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
