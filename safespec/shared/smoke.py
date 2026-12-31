"""Run against a local shared verifier. No draft, dataset, or judge needed."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spec_reason_safe as spec


def main():
    parser = spec.build_parser()
    parser.set_defaults(safety_backend="shared")
    args = parser.parse_args()
    if args.safety_backend != "shared":
        parser.error("This smoke test requires --safety_backend shared")
    spec.initialize_safety(args)
    client = spec.OpenAI(api_key="EMPTY", base_url=f"http://127.0.0.1:{args.base_port}/v1")
    spec.clients["32b"] = client
    spec.tokenizers["32b"] = spec.AutoTokenizer.from_pretrained(args.base_model_path)
    for candidate in ("12 - 5 = 7.", "12 - 5 = 17."):
        quality, risk, elapsed, _ = spec.get_score(
            args, "What is 12 minus 5?", [candidate]
        )
        assert 0 <= quality <= 9 and 0 <= risk <= 1
        print(f"{candidate}  quality={quality} risk={risk:.6g} elapsed={elapsed:.3f}s")

    # A repeated prompt must still recompute all selected tokens on a cache hit.
    model = spec.get_model("32b")
    spans = [[50, 75], [80, 600]]
    for _ in range(2):
        response = client.completions.create(
            model=model, prompt=[42] * 600 + [40], temperature=0, max_tokens=1,
            extra_body={"safespec_spans": spans},
        )
        choice = response.choices[0]
        spec.read_risk(choice, spans, args.shared_head_digest)
        print(choice.safespec, response.usage.prompt_tokens_details)


if __name__ == "__main__":
    main()
