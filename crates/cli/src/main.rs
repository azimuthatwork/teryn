//! `ternary-engine` command-line entry point.
//!
//! Phase 2 adds one-shot generation (task 2.2/2.3), Phase 3 adds the `serve`
//! HTTP server (task 3.1), and Phase 4 adds the full interactive REPL
//! (task 4.1).

use clap::{Parser, Subcommand};

/// Ternary Engine — Thai ternary-weight LLM inference engine.
#[derive(Parser)]
#[command(name = "ternary-engine", version, about)]
struct Cli {
    /// Path to the ternary model file.
    #[arg(short, long)]
    model: Option<String>,

    /// Optional prompt; run one generation and print the result (Phase 2).
    #[arg(short, long)]
    prompt: Option<String>,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Start the HTTP server (llama.cpp-style + OpenAI-compatible; Phase 3).
    Serve {
        /// Path to the ternary model file.
        #[arg(short, long)]
        model: String,

        /// Port to listen on.
        #[arg(short, long, default_value_t = 8080)]
        port: u16,
    },
}

fn main() {
    let Cli {
        model,
        prompt,
        command,
    } = Cli::parse();

    match command {
        Some(Command::Serve { model, port }) => serve(&model, port),
        None => run_generation(&model, &prompt),
    }
}

/// `serve` subcommand: delegates to the server crate (Phase 3 stub).
fn serve(model: &str, port: u16) {
    eprintln!("Starting ternary-engine server on port {port} with model {model} ...");
    match server::serve(model, port) {
        Ok(()) => eprintln!("Server stopped."),
        Err(e) => {
            eprintln!("error: {e}");
            eprintln!("(The HTTP server is implemented in Phase 3 / Milestone M3.)");
            std::process::exit(1);
        }
    }
}

/// Default mode: one-shot generation over `runtime::generate` (Phase 2 stub).
fn run_generation(model_path: &Option<String>, prompt: &Option<String>) {
    match (model_path, prompt) {
        (Some(model_path), Some(prompt)) => {
            let model = runtime::Model {
                name: model_path.clone(),
            };
            match runtime::generate(
                &model,
                &tokenizer::CharTokenizer,
                prompt,
                &runtime::GenerationParams::default(),
            ) {
                Ok(out) => println!("{out}"),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        _ => {
            eprintln!("ternary-engine: Thai ternary-weight LLM inference engine");
            eprintln!();
            eprintln!("Usage hints:");
            eprintln!("  ternary-engine --model <model.bin> --prompt <text>   one-shot generation (Phase 2)");
            eprintln!(
                "  ternary-engine serve --model <model.bin> --port 8080  HTTP server (Phase 3)"
            );
            eprintln!();
            eprintln!("The interactive REPL arrives in Phase 4 (Milestone M4).");
            eprintln!("See PLAN.md for the roadmap and TASKS.md for progress.");
        }
    }
}
