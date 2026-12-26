"""Try an individual comment without loading the ViHOS splits."""
from compare import compare
from detector import parser


def main():
    cli = parser(__doc__, inference=True)
    cli.add_argument("--text")
    args = cli.parse_args()
    text = args.text if args.text is not None else input("Nhập bình luận tiếng Việt: ")
    if not text.strip():
        cli.error("Empty comment")
    config, results, errors, _ = compare([text], args)
    print(f"\nNgưỡng độc hại {config['threshold']:.2f}")
    for method, rows in results.items():
        r = rows[0]
        print(method, "Độc hại" if r["prediction"] else "Sạch",
              f"| P(độc hại) {r['probability']:.2%} |", r["text"])
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
