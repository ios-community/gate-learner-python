# FILE: benches/mlp_benchmark.py
"""Performance benchmarks for the Gate Learner core engine using pyperf."""

import atexit
import sys
from pathlib import Path
import pyperf

from gate_learner.core import (
    ActivationType,
    AdamOptimizer,
    MultilayerPerceptron,
    NetworkConfig,
    relu,
    sigmoid,
)


def format_time(seconds: float) -> str:
    """Format seconds into a human-readable time string."""
    if seconds >= 1.0:
        return f"{seconds:.2f} s"
    elif seconds >= 1e-3:
        return f"{seconds * 1e3:.2f} ms"
    elif seconds >= 1e-6:
        return f"{seconds * 1e6:.2f} us"
    else:
        return f"{seconds * 1e9:.2f} ns"


def generate_html_report(json_path: Path, html_path: Path) -> None:
    """Generate a structured HTML report from the pyperf JSON output."""
    try:
        suite = pyperf.BenchmarkSuite.load(str(json_path))
    except Exception as e:
        print(f"Error loading benchmark suite for HTML generation: {e}", file=sys.stderr)
        return

    rows = []
    for bench in suite.get_benchmarks():
        name = bench.get_name()
        values = bench.get_values()
        if not values:
            continue
        mean_val = bench.mean()
        stdev_val = bench.stdev() if len(values) > 1 else 0.0
        median_val = bench.median()
        runs_count = len(values)

        rows.append(f"""
            <tr>
                <td><strong>{name}</strong></td>
                <td>{format_time(mean_val)}</td>
                <td>{format_time(stdev_val)}</td>
                <td>{format_time(median_val)}</td>
                <td>{runs_count}</td>
            </tr>
        """)

    metadata_html = ""
    metadata = suite.get_metadata()
    if metadata:
        metadata_html = "<div class='meta-box'><div class='meta-title'>System Metadata</div><ul>"
        for key in sorted(metadata.keys()):
            val = metadata[key]
            metadata_html += f"<li><strong>{key}:</strong> {val}</li>"
        metadata_html += "</ul></div>"

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Gate Learner Benchmark Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background-color: #1e293b;
            color: #f8fafc;
            margin: 0;
            padding: 2rem;
        }}
        .container {{
            max-width: 1000px;
            margin: 0 auto;
        }}
        h1 {{
            color: #38bdf8;
            border-bottom: 2px solid #334155;
            padding-bottom: 0.5rem;
            margin-bottom: 0.5rem;
        }}
        p {{
            color: #94a3b8;
            margin-top: 0;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 1.5rem;
            background-color: #0f172a;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        }}
        th, td {{
            padding: 1rem;
            text-align: left;
            border-bottom: 1px solid #1e293b;
        }}
        th {{
            background-color: #1e293b;
            color: #38bdf8;
            font-weight: 600;
        }}
        tr:last-child td {{
            border-bottom: none;
        }}
        tr:nth-child(even) {{
            background-color: #111827;
        }}
        tr:hover {{
            background-color: #1e293b;
        }}
        .meta-box {{
            background-color: #0f172a;
            padding: 1.5rem;
            border-radius: 8px;
            margin-top: 2rem;
            border: 1px solid #334155;
        }}
        .meta-title {{
            color: #38bdf8;
            font-weight: bold;
            font-size: 1.1rem;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid #334155;
            padding-bottom: 0.25rem;
        }}
        ul {{
            list-style-type: none;
            padding-left: 0;
            margin: 0;
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
            gap: 0.5rem;
        }}
        li {{
            font-size: 0.9rem;
            color: #cbd5e1;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Gate Learner Benchmark Report</h1>
        <p>Performance benchmarks for the Gate Learner core engine using <code>pyperf</code>.</p>

        <table>
            <thead>
                <tr>
                    <th>Benchmark Name</th>
                    <th>Mean</th>
                    <th>Std Dev</th>
                    <th>Median</th>
                    <th>Runs</th>
                </tr>
            </thead>
            <tbody>
                {"".join(rows)}
            </tbody>
        </table>

        {metadata_html}
    </div>
</body>
</html>
"""
    try:
        html_path.write_text(html_content, encoding="utf-8")
        print(f"HTML benchmark report successfully generated at: {html_path}")
    except Exception as e:
        print(f"Failed to write HTML report: {e}", file=sys.stderr)


def register_benchmarks(runner: pyperf.Runner) -> None:
    """Register all benchmarks with the pyperf runner."""
    # 1. Sigmoid Activation
    runner.bench_func("sigmoid", sigmoid, 0.5)

    # 2. ReLU Activation
    runner.bench_func("relu", relu, 0.5)

    # 3. Forward Wide 128
    config_wide = NetworkConfig(
        input_size=2,
        hidden_sizes=[128],
        output_size=1,
        hidden_activation=ActivationType.RELU,
    )
    mlp_wide = MultilayerPerceptron(config_wide, seed=42)
    runner.bench_func("forward_wide_128", mlp_wide.forward, [1.0, 0.0], [0.0])

    # 4. Forward Deep 5 Layers
    config_deep = NetworkConfig(
        input_size=2,
        hidden_sizes=[4, 4, 4, 4, 4],
        output_size=1,
        hidden_activation=ActivationType.SIGMOID,
    )
    mlp_deep = MultilayerPerceptron(config_deep, seed=42)
    runner.bench_func("forward_deep_5_layers", mlp_deep.forward, [1.0, 0.0], [0.0])

    # 5. Forward Input 2
    config_in2 = NetworkConfig(
        input_size=2,
        hidden_sizes=[4],
        output_size=1,
        hidden_activation=ActivationType.RELU,
    )
    mlp_in2 = MultilayerPerceptron(config_in2, seed=42)
    runner.bench_func("forward_input_2", mlp_in2.forward, [1.0, 0.0], [0.0])

    # 6. Forward Input 32
    config_in32 = NetworkConfig(
        input_size=32,
        hidden_sizes=[64],
        output_size=1,
        hidden_activation=ActivationType.RELU,
    )
    mlp_in32 = MultilayerPerceptron(config_in32, seed=42)
    runner.bench_func("forward_input_32", mlp_in32.forward, [1.0] * 32, [0.0])

    # 7. Adam Updates
    for batch_size in [1, 16, 64]:
        config_adam = NetworkConfig(
            input_size=2,
            hidden_sizes=[4],
            output_size=1,
            hidden_activation=ActivationType.RELU,
        )
        mlp_adam = MultilayerPerceptron(config_adam, seed=42)
        optimizer = AdamOptimizer(mlp_adam)
        mlp_adam.accumulate_gradients([1.0, 0.0], [1.0])

        runner.bench_func(
            f"adam_update_batch_{batch_size}",
            optimizer.update,
            mlp_adam,
            0.01,
            0.0001,
            batch_size,
        )


if __name__ == "__main__":
    # Mendeteksi argumen output file untuk HTML generation
    output_file = None
    for idx, arg in enumerate(sys.argv):
        if arg in ("-o", "--output") and idx + 1 < len(sys.argv):
            output_file = Path(sys.argv[idx + 1])
            break

    is_worker = any(arg.startswith("--worker") for arg in sys.argv)

    # Daftarkan handler atexit hanya pada proses utama jika output JSON ditentukan
    if not is_worker and output_file:
        def on_exit():
            if output_file.exists():
                html_file = output_file.with_suffix(".html")
                generate_html_report(output_file, html_file)
        atexit.register(on_exit)

    runner = pyperf.Runner()
    register_benchmarks(runner)
