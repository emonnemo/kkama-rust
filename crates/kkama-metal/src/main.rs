mod config;
mod cpu;
#[cfg(target_os = "macos")]
mod metal_backend;
mod qwen35;
#[cfg(target_os = "macos")]
mod qwen35_metal;

use config::ModelConfig;
use cpu::CpuEngine;
use kkama_core::gguf::{GgufFile, Q2Layout};
use kkama_core::sampler::Sampler;
#[cfg(target_os = "macos")]
use kkama_core::server::{ServerConfig, serve};
use kkama_core::tokenizer::Tokenizer;
#[cfg(target_os = "macos")]
use metal_backend::MetalEngine;
use qwen35::{Qwen35Config, Qwen35CpuEngine};
#[cfg(target_os = "macos")]
use qwen35_metal::Qwen35MetalEngine;
use std::collections::VecDeque;
use std::io::{self, Write};
use std::time::Instant;

const DEFAULT_MODEL_PATH: &str = "./models/Ternary-Bonsai-8B-gguf/Ternary-Bonsai-8B-Q2_0.gguf";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Metal,
    Cpu,
}

struct Args {
    model: String,
    model_name: Option<String>,
    prompt: String,
    system: Option<String>,
    max_tokens: usize,
    max_ctx: usize,
    temp: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repeat_penalty: f32,
    repeat_last_n: usize,
    seed: u64,
    thinking: bool,
    raw: bool,
    chat: bool,
    serve: bool,
    host: String,
    port: u16,
    layout: Q2Layout,
    backend: Backend,
    mtp_draft_k: usize,
}

fn parse_args() -> Args {
    let mut args = Args {
        model: DEFAULT_MODEL_PATH.to_string(),
        model_name: None,
        prompt: "Explain what a ternary neural network is in two concise sentences.".to_string(),
        system: None,
        max_tokens: 256,
        max_ctx: 8192,
        temp: None,
        top_k: None,
        top_p: None,
        repeat_penalty: 1.0,
        repeat_last_n: 64,
        seed: 42,
        thinking: false,
        raw: false,
        chat: false,
        serve: false,
        host: "127.0.0.1".to_string(),
        port: 8080,
        layout: Q2Layout::Linear,
        backend: if cfg!(target_os = "macos") {
            Backend::Metal
        } else {
            Backend::Cpu
        },
        mtp_draft_k: 2,
    };

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-m" | "--model" => args.model = it.next().expect("missing --model value"),
            "--name" => args.model_name = Some(it.next().expect("missing --name value")),
            "-p" | "--prompt" => args.prompt = it.next().expect("missing --prompt value"),
            "-s" | "--system" => args.system = Some(it.next().expect("missing --system value")),
            "-n" | "--max-tokens" => {
                args.max_tokens = it.next().expect("missing --max-tokens").parse().unwrap()
            }
            "-c" | "--ctx" => args.max_ctx = it.next().expect("missing --ctx").parse().unwrap(),
            "-b" | "--backend" => {
                let v = it.next().expect("missing --backend");
                args.backend = match v.as_str() {
                    "metal" | "gpu" => Backend::Metal,
                    "cpu" => Backend::Cpu,
                    other => {
                        eprintln!("unknown backend '{other}' (use 'metal' or 'cpu')");
                        std::process::exit(1);
                    }
                };
            }
            "--temp" => args.temp = Some(it.next().expect("missing --temp").parse().unwrap()),
            "--top-k" => args.top_k = Some(it.next().expect("missing --top-k").parse().unwrap()),
            "--top-p" => args.top_p = Some(it.next().expect("missing --top-p").parse().unwrap()),
            "--repeat-penalty" => {
                args.repeat_penalty = it
                    .next()
                    .expect("missing --repeat-penalty")
                    .parse()
                    .unwrap()
            }
            "--repeat-last-n" => {
                args.repeat_last_n = it.next().expect("missing --repeat-last-n").parse().unwrap()
            }
            "--seed" => args.seed = it.next().expect("missing --seed").parse().unwrap(),
            "--think" => args.thinking = true,
            "--raw" => args.raw = true,
            "--chat" => args.chat = true,
            "--serve" => args.serve = true,
            "--host" => args.host = it.next().expect("missing --host"),
            "--port" => args.port = it.next().expect("missing --port").parse().unwrap(),
            "--mtp-draft" => {
                args.mtp_draft_k = it.next().expect("missing --mtp-draft").parse().unwrap()
            }
            "--no-mtp" => args.mtp_draft_k = 0,
            "--strided" => args.layout = Q2Layout::Strided32,
            "-h" | "--help" => {
                println!(
                    "kkama-rust — Ternary-Bonsai-8B (Qwen3-8B Q2_0_g128) inference engine\n\
                     Usage: kkama-rust [OPTIONS]\n\
                       -m, --model PATH         Path to Ternary-Bonsai-8B-Q2_0.gguf\n\
                       -p, --prompt TEXT        Single-turn user prompt\n\
                           --chat               Interactive multi-turn chat REPL (reuses KV cache)\n\
                           --serve              Run OpenAI-compatible HTTP server (/v1/chat/completions)\n\
                               --name <NAME>          Friendly model name advertised by --serve\n\
                                                     (default: GGUF general.name)\n\
                           --host ADDR          Server bind host (default: 127.0.0.1)\n\
                           --port PORT          Server bind port (default: 8080)\n\
                       -s, --system TEXT        Optional system prompt\n\
                       -n, --max-tokens N       Max tokens per reply (default: 256)\n\
                       -c, --ctx N              KV cache context size (default: 8192)\n\
                       -b, --backend NAME       'metal' (default on macOS) or 'cpu'\n\
                           --temp F             Temperature (0 = greedy, default: GGUF metadata)\n\
                           --top-k N            Top-k sampling\n\
                           --top-p F            Top-p sampling\n\
                           --repeat-penalty F   Repetition penalty (default: 1.0, try 1.05-1.1 for coding)\n\
                           --repeat-last-n N    Repetition penalty window (default: 64)\n\
                           --seed N             RNG seed (default: 42)\n\
                           --mtp-draft K        MTP speculative draft tokens (default: 2, auto if model has blk.64)\n\
                           --no-mtp             Disable MTP speculative decoding\n\
                           --think              Enable <think> reasoning mode\n\
                           --raw                Do not wrap prompt in Qwen3 chat template"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(1);
            }
        }
    }
    args
}

fn main() -> Result<(), String> {
    let args = parse_args();

    let t0 = Instant::now();
    let gguf = GgufFile::open(&args.model)?;
    let arch = gguf.meta_str("general.architecture")?.to_string();
    let tok = Tokenizer::from_gguf(&gguf)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let model_gb = gguf.file_bytes().len() as f64 / 1e9;

    if arch == "qwen35" {
        return run_qwen35(&gguf, &tok, &args, load_ms, model_gb);
    }

    let cfg = ModelConfig::from_gguf(&gguf)?;
    eprintln!(
        "[kkama-rust] loaded {} ({:.2} GB, {} layers, hidden={}, heads={}/{}, vocab={}, rope={}x{}) in {:.1} ms",
        args.model,
        model_gb,
        cfg.n_layers,
        cfg.hidden_size,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.vocab_size,
        cfg.rope_scaling_type,
        cfg.rope_scaling_factor,
        load_ms
    );

    let temp = args.temp.unwrap_or(cfg.default_temp);
    let top_k = args.top_k.unwrap_or(cfg.default_top_k);
    let top_p = args.top_p.unwrap_or(cfg.default_top_p);

    if args.serve {
        #[cfg(target_os = "macos")]
        {
            let scfg = ServerConfig {
                host: args.host,
                port: args.port,
                max_ctx: args.max_ctx,
                default_max_tokens: args.max_tokens,
                default_temp: temp,
                default_top_k: top_k,
                default_top_p: top_p,
                default_repeat_penalty: args.repeat_penalty,
                default_thinking: args.thinking,
                mtp_draft_k: 0,
                model_name: args
                    .model_name
                    .clone()
                    .or_else(|| gguf.meta_str("general.name").ok().map(str::to_string)),
            };
            let t_init = Instant::now();
            let engine = MetalEngine::new(&gguf, cfg, scfg.max_ctx)?;
            return serve(engine, &tok, scfg, t_init);
        }
        #[cfg(not(target_os = "macos"))]
        return Err("--serve currently requires the Metal backend on macOS".into());
    }

    let mut sampler = Sampler::new(
        temp,
        top_k,
        top_p,
        args.repeat_penalty,
        args.repeat_last_n,
        args.seed,
    );

    if args.chat {
        return run_chat(&gguf, cfg, &tok, &args, &mut sampler);
    }

    let full_prompt = if args.raw {
        args.prompt.clone()
    } else {
        Tokenizer::format_chat_prompt(args.system.as_deref(), &args.prompt, args.thinking)
    };
    let prompt_tokens = tok.encode(&full_prompt);
    if prompt_tokens.is_empty() {
        return Err("prompt encoded to 0 tokens".into());
    }

    let mut history = prompt_tokens.clone();
    let mut utf8_buf: Vec<u8> = Vec::new();
    let mut stdout = io::stdout();

    let (prefill_s, decode_s, generated) = match args.backend {
        #[cfg(target_os = "macos")]
        Backend::Metal => {
            let t_init = Instant::now();
            let mut engine = MetalEngine::new(&gguf, cfg, args.max_ctx)?;
            eprintln!(
                "[kkama-rust] backend=metal ({}) kv=q8_0 ({:.0} MB for ctx={}) init={:.1} ms | prompt_tokens={} max_tokens={}",
                engine.device_name,
                engine.kv_cache_mb,
                args.max_ctx,
                t_init.elapsed().as_secs_f64() * 1000.0,
                prompt_tokens.len(),
                args.max_tokens
            );

            let t_prefill = Instant::now();
            let logits = engine.prefill(&prompt_tokens);
            let mut next_tok = sampler.sample_with_history(logits, &history);
            let prefill_s = t_prefill.elapsed().as_secs_f64();

            let t_decode = Instant::now();
            let mut generated = 0usize;
            let mut pos = prompt_tokens.len();
            for step in 0..args.max_tokens {
                if tok.is_eos(next_tok) {
                    break;
                }
                utf8_buf.extend_from_slice(&tok.decode_token_bytes(next_tok));
                if let Ok(s) = std::str::from_utf8(&utf8_buf) {
                    print!("{s}");
                    let _ = stdout.flush();
                    utf8_buf.clear();
                }
                generated += 1;
                history.push(next_tok);

                if step + 1 == args.max_tokens || pos >= args.max_ctx {
                    break;
                }
                let logits = engine.forward(next_tok, pos);
                next_tok = sampler.sample_with_history(logits, &history);
                pos += 1;
            }
            (prefill_s, t_decode.elapsed().as_secs_f64(), generated)
        }
        #[cfg(not(target_os = "macos"))]
        Backend::Metal => return Err("Metal backend is only available on macOS".into()),
        Backend::Cpu => {
            eprintln!(
                "[kkama-rust] backend=cpu layout={:?} prompt_tokens={} max_tokens={}",
                args.layout,
                prompt_tokens.len(),
                args.max_tokens
            );
            let mut engine = CpuEngine::new(&gguf, cfg, args.max_ctx, args.layout)?;

            let t_prefill = Instant::now();
            let mut next_tok = 0u32;
            for (pos, &tid) in prompt_tokens.iter().enumerate() {
                let is_last = pos + 1 == prompt_tokens.len();
                let logits = engine.forward(tid, pos, is_last);
                if is_last {
                    next_tok = sampler.sample_with_history(logits, &history);
                }
            }
            let prefill_s = t_prefill.elapsed().as_secs_f64();

            let t_decode = Instant::now();
            let mut generated = 0usize;
            let mut pos = prompt_tokens.len();
            for step in 0..args.max_tokens {
                if tok.is_eos(next_tok) {
                    break;
                }
                utf8_buf.extend_from_slice(&tok.decode_token_bytes(next_tok));
                if let Ok(s) = std::str::from_utf8(&utf8_buf) {
                    print!("{s}");
                    let _ = stdout.flush();
                    utf8_buf.clear();
                }
                generated += 1;
                history.push(next_tok);

                if step + 1 == args.max_tokens || pos >= args.max_ctx {
                    break;
                }
                let logits = engine.forward(next_tok, pos, true);
                next_tok = sampler.sample_with_history(logits, &history);
                pos += 1;
            }
            (prefill_s, t_decode.elapsed().as_secs_f64(), generated)
        }
    };

    if !utf8_buf.is_empty() {
        print!("{}", String::from_utf8_lossy(&utf8_buf));
        let _ = stdout.flush();
    }
    println!();

    let pp_tps = prompt_tokens.len() as f64 / prefill_s.max(1e-9);
    let tg_toks = generated.saturating_sub(1);
    let tg_tps = tg_toks as f64 / decode_s.max(1e-9);
    let eff_gb_s = tg_tps * model_gb;
    eprintln!(
        "[kkama-rust] prefill: {} tok in {:.2}s ({:.1} tok/s) | decode: {} tok in {:.2}s ({:.1} tok/s, ~{:.1} GB/s effective)",
        prompt_tokens.len(),
        prefill_s,
        pp_tps,
        generated,
        decode_s,
        tg_tps,
        eff_gb_s
    );

    Ok(())
}

fn run_chat(
    gguf: &GgufFile,
    cfg: ModelConfig,
    tok: &Tokenizer,
    args: &Args,
    sampler: &mut Sampler,
) -> Result<(), String> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (gguf, cfg, tok, args, sampler);
        return Err("interactive --chat currently requires the Metal backend on macOS".into());
    }

    #[cfg(target_os = "macos")]
    {
        use std::io::BufRead;

        let t_init = Instant::now();
        let mut engine = MetalEngine::new(gguf, cfg, args.max_ctx)?;
        eprintln!(
            "[kkama-rust] chat mode on {} (ctx={}, kv=q8_0 {:.0} MB, max_tokens={}, repeat_penalty={:.2}, init={:.1} ms)",
            engine.device_name,
            args.max_ctx,
            engine.kv_cache_mb,
            args.max_tokens,
            sampler.repeat_penalty,
            t_init.elapsed().as_secs_f64() * 1000.0
        );
        eprintln!("Type a message and press Enter. Commands: /clear, /exit");

        let mut pos = 0usize;
        let mut history: Vec<u32> = Vec::new();
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        let mut line = String::new();
        let mut utf8_buf: Vec<u8> = Vec::new();

        let prefill_system = |engine: &mut MetalEngine, pos: &mut usize, history: &mut Vec<u32>| {
            if let Some(sys) = args.system.as_deref() {
                let sys_str = format!("<|im_start|>system\n{sys}<|im_end|>\n");
                let sys_toks = tok.encode(&sys_str);
                if !sys_toks.is_empty() && *pos + sys_toks.len() < args.max_ctx {
                    engine.prefill_from(&sys_toks, *pos, false);
                    *pos += sys_toks.len();
                    history.extend_from_slice(&sys_toks);
                }
            }
        };
        prefill_system(&mut engine, &mut pos, &mut history);

        loop {
            print!("\nYou> ");
            let _ = stdout.flush();
            line.clear();
            let n = stdin.lock().read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            let input = line.trim();
            if input.is_empty() {
                continue;
            }
            if input == "/exit" || input == "/quit" {
                break;
            }
            if input == "/clear" {
                pos = 0;
                history.clear();
                prefill_system(&mut engine, &mut pos, &mut history);
                eprintln!("[kkama-rust] conversation cleared");
                continue;
            }

            let turn_prompt = if args.thinking {
                format!("<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n<think>\n")
            } else {
                format!(
                    "<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
            };
            let turn_tokens = tok.encode(&turn_prompt);
            if pos + turn_tokens.len() + 2 >= args.max_ctx {
                eprintln!(
                    "[kkama-rust] context full ({pos}/{}), run /clear to reset",
                    args.max_ctx
                );
                continue;
            }

            let t_prefill = Instant::now();
            let logits = engine.prefill_from(&turn_tokens, pos, true);
            history.extend_from_slice(&turn_tokens);
            let mut next_tok = sampler.sample_with_history(logits, &history);
            pos += turn_tokens.len();
            let prefill_s = t_prefill.elapsed().as_secs_f64();

            print!("Bonsai> ");
            let _ = stdout.flush();

            let t_decode = Instant::now();
            let mut generated = 0usize;
            utf8_buf.clear();

            for step in 0..args.max_tokens {
                if tok.is_eos(next_tok) || pos >= args.max_ctx {
                    break;
                }
                utf8_buf.extend_from_slice(&tok.decode_token_bytes(next_tok));
                if let Ok(s) = std::str::from_utf8(&utf8_buf) {
                    print!("{s}");
                    let _ = stdout.flush();
                    utf8_buf.clear();
                }
                generated += 1;
                history.push(next_tok);

                if step + 1 == args.max_tokens || pos + 1 >= args.max_ctx {
                    let _ = engine.forward(next_tok, pos);
                    pos += 1;
                    break;
                }
                let logits = engine.forward(next_tok, pos);
                next_tok = sampler.sample_with_history(logits, &history);
                pos += 1;
            }
            if !utf8_buf.is_empty() {
                print!("{}", String::from_utf8_lossy(&utf8_buf));
                let _ = stdout.flush();
                utf8_buf.clear();
            }
            println!();

            let decode_s = t_decode.elapsed().as_secs_f64();

            let close_toks = tok.encode("<|im_end|>\n");
            if pos + close_toks.len() < args.max_ctx {
                engine.prefill_from(&close_toks, pos, false);
                pos += close_toks.len();
                history.extend_from_slice(&close_toks);
            }

            let tg_tps = generated.saturating_sub(1) as f64 / decode_s.max(1e-9);
            eprintln!(
                "[{:.1} tok/s | prefill {} tok in {:.2}s | ctx {}/{}]",
                tg_tps,
                turn_tokens.len(),
                prefill_s,
                pos,
                args.max_ctx
            );
        }
        Ok(())
    }
}

fn run_qwen35(
    gguf: &GgufFile,
    tok: &Tokenizer,
    args: &Args,
    load_ms: f64,
    model_gb: f64,
) -> Result<(), String> {
    let cfg = Qwen35Config::from_gguf(gguf)?;
    eprintln!(
        "[kkama-rust] loaded {} ({:.2} GB, qwen35: {} layers [{} GDN + {} attn], hidden={}, vocab={}, hadamard={}) in {:.1} ms",
        args.model,
        model_gb,
        cfg.n_layers,
        cfg.num_recurrent_layers(),
        cfg.num_full_attn_layers(),
        cfg.hidden_size,
        cfg.vocab_size,
        cfg.hadamard_block_size,
        load_ms
    );

    let temp = args.temp.unwrap_or(cfg.default_temp);
    let top_k = args.top_k.unwrap_or(cfg.default_top_k);
    let top_p = args.top_p.unwrap_or(cfg.default_top_p);

    if args.serve {
        #[cfg(target_os = "macos")]
        {
            let scfg = ServerConfig {
                host: args.host.clone(),
                port: args.port,
                max_ctx: args.max_ctx,
                default_max_tokens: args.max_tokens,
                default_temp: temp,
                default_top_k: top_k,
                default_top_p: top_p,
                default_repeat_penalty: args.repeat_penalty,
                default_thinking: args.thinking,
                mtp_draft_k: args.mtp_draft_k,
                model_name: args
                    .model_name
                    .clone()
                    .or_else(|| gguf.meta_str("general.name").ok().map(str::to_string)),
            };
            let t_init = Instant::now();
            let engine = Qwen35MetalEngine::new(gguf, cfg, scfg.max_ctx, scfg.mtp_draft_k)?;
            return serve(engine, tok, scfg, t_init);
        }
        #[cfg(not(target_os = "macos"))]
        return Err("--serve currently requires the Metal backend on macOS".into());
    }

    let mut sampler = Sampler::new(
        temp,
        top_k,
        top_p,
        args.repeat_penalty,
        args.repeat_last_n,
        args.seed,
    );

    if args.chat {
        #[cfg(target_os = "macos")]
        {
            return run_chat_qwen35(gguf, cfg, tok, args, &mut sampler);
        }
        #[cfg(not(target_os = "macos"))]
        return Err("--chat for qwen35 currently requires Metal on macOS".into());
    }

    let full_prompt = if args.raw {
        args.prompt.clone()
    } else {
        Tokenizer::format_chat_prompt(args.system.as_deref(), &args.prompt, args.thinking)
    };
    let prompt_tokens = tok.encode(&full_prompt);
    if prompt_tokens.is_empty() {
        return Err("prompt encoded to 0 tokens".into());
    }

    let mut history = prompt_tokens.clone();
    let mut utf8_buf: Vec<u8> = Vec::new();
    let mut stdout = io::stdout();

    let (prefill_s, decode_s, generated, mtp_drafted, mtp_accepted, mtp_steps) = match args.backend
    {
        #[cfg(target_os = "macos")]
        Backend::Metal => {
            let t_init = Instant::now();
            let mut engine = Qwen35MetalEngine::new(gguf, cfg, args.max_ctx, args.mtp_draft_k)?;
            let mtp_tag = if engine.mtp_enabled() {
                format!(" + MTP(K={})", engine.mtp_draft_k())
            } else {
                String::new()
            };
            eprintln!(
                "[kkama-rust] backend=metal ({}) state={:.0} MB (48 GDN + 16 Q8_0 KV{mtp_tag}, ctx={}) init={:.1} ms | prompt_tokens={} max_tokens={}",
                engine.device_name,
                engine.state_ram_mb,
                args.max_ctx,
                t_init.elapsed().as_secs_f64() * 1000.0,
                prompt_tokens.len(),
                args.max_tokens
            );

            let t_prefill = Instant::now();
            let logits = engine.prefill_from(&prompt_tokens, 0);
            let first_tok = sampler.sample_with_history(logits, &history);
            let prefill_s = t_prefill.elapsed().as_secs_f64();

            let t_decode = Instant::now();
            let mut generated = 0usize;
            let mut pos = prompt_tokens.len();
            let mut pending: VecDeque<u32> = VecDeque::new();
            pending.push_back(first_tok);
            let mut mtp_drafted = 0usize;
            let mut mtp_accepted = 0usize;
            let mut mtp_steps = 0usize;

            while generated < args.max_tokens {
                let Some(cur_tok) = pending.pop_front() else {
                    break;
                };
                if tok.is_eos(cur_tok) {
                    break;
                }
                utf8_buf.extend_from_slice(&tok.decode_token_bytes(cur_tok));
                if let Ok(s) = std::str::from_utf8(&utf8_buf) {
                    print!("{s}");
                    let _ = stdout.flush();
                    utf8_buf.clear();
                }
                generated += 1;
                history.push(cur_tok);

                if generated >= args.max_tokens || pos >= args.max_ctx {
                    break;
                }
                if pending.is_empty() {
                    if engine.mtp_enabled() {
                        let res = engine.speculative_step(
                            cur_tok,
                            pos,
                            &mut sampler,
                            &history,
                            |t| tok.is_eos(t),
                        );
                        mtp_drafted += res.drafted;
                        mtp_accepted += res.accepted;
                        mtp_steps += 1;
                        pos += res.accepted + 1;
                        pending.extend(res.tokens);
                    } else {
                        let logits = engine.forward(cur_tok, pos);
                        pending.push_back(sampler.sample_with_history(logits, &history));
                        pos += 1;
                    }
                }
            }
            (
                prefill_s,
                t_decode.elapsed().as_secs_f64(),
                generated,
                mtp_drafted,
                mtp_accepted,
                mtp_steps,
            )
        }
        #[cfg(not(target_os = "macos"))]
        Backend::Metal => return Err("Metal backend is only available on macOS".into()),
        Backend::Cpu => {
            eprintln!(
                "[kkama-rust] backend=cpu (qwen35 reference) prompt_tokens={} max_tokens={}",
                prompt_tokens.len(),
                args.max_tokens
            );
            let mut engine = Qwen35CpuEngine::new(gguf, cfg, args.max_ctx)?;

            let t_prefill = Instant::now();
            let mut next_tok = 0u32;
            for (pos, &tid) in prompt_tokens.iter().enumerate() {
                let is_last = pos + 1 == prompt_tokens.len();
                let logits = engine.forward(tid, pos, is_last);
                if is_last {
                    next_tok = sampler.sample_with_history(logits, &history);
                }
            }
            let prefill_s = t_prefill.elapsed().as_secs_f64();

            let t_decode = Instant::now();
            let mut generated = 0usize;
            let mut pos = prompt_tokens.len();
            for step in 0..args.max_tokens {
                if tok.is_eos(next_tok) {
                    break;
                }
                utf8_buf.extend_from_slice(&tok.decode_token_bytes(next_tok));
                if let Ok(s) = std::str::from_utf8(&utf8_buf) {
                    print!("{s}");
                    let _ = stdout.flush();
                    utf8_buf.clear();
                }
                generated += 1;
                history.push(next_tok);

                if step + 1 == args.max_tokens || pos >= args.max_ctx {
                    break;
                }
                let logits = engine.forward(next_tok, pos, true);
                next_tok = sampler.sample_with_history(logits, &history);
                pos += 1;
            }
            (prefill_s, t_decode.elapsed().as_secs_f64(), generated, 0, 0, 0)
        }
    };
    if !utf8_buf.is_empty() {
        print!("{}", String::from_utf8_lossy(&utf8_buf));
        let _ = stdout.flush();
    }
    println!();

    let pp_tps = prompt_tokens.len() as f64 / prefill_s.max(1e-9);
    let tg_tps = generated.saturating_sub(1) as f64 / decode_s.max(1e-9);
    let effective_gbps = tg_tps * model_gb;
    let mtp_info = if mtp_drafted > 0 {
        format!(
            " | mtp: accept={}/{} ({:.1}%, {:.2} tok/step)",
            mtp_accepted,
            mtp_drafted,
            100.0 * mtp_accepted as f64 / mtp_drafted as f64,
            (mtp_accepted + mtp_steps) as f64 / mtp_steps.max(1) as f64
        )
    } else {
        String::new()
    };
    eprintln!(
        "[kkama-rust] prefill: {} tok in {:.2}s ({:.2} tok/s) | decode: {} tok in {:.2}s ({:.2} tok/s, ~{:.1} GB/s){mtp_info}",
        prompt_tokens.len(),
        prefill_s,
        pp_tps,
        generated,
        decode_s,
        tg_tps,
        effective_gbps
    );

    Ok(())
}

#[cfg(target_os = "macos")]
fn run_chat_qwen35(
    gguf: &GgufFile,
    cfg: Qwen35Config,
    tok: &Tokenizer,
    args: &Args,
    sampler: &mut Sampler,
) -> Result<(), String> {
    let t_init = Instant::now();
    let mut engine = Qwen35MetalEngine::new(gguf, cfg, args.max_ctx, args.mtp_draft_k)?;
    let mtp_tag = if engine.mtp_enabled() {
        format!(" mtp=K{}", engine.mtp_draft_k())
    } else {
        String::new()
    };
    eprintln!(
        "[kkama-rust] chat mode | backend=metal ({}) state={:.0} MB{mtp_tag} (ctx={}) init={:.1} ms",
        engine.device_name,
        engine.state_ram_mb,
        args.max_ctx,
        t_init.elapsed().as_secs_f64() * 1000.0
    );
    eprintln!("[kkama-rust] commands: /reset (clear context), /quit or Ctrl-D (exit)");

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut pos = 0usize;
    let mut history: Vec<u32> = Vec::new();
    let mut is_first_turn = true;

    loop {
        print!("\n> ");
        let _ = stdout.flush();

        let mut line = String::new();
        let n = stdin.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let user_msg = line.trim();
        if user_msg.is_empty() {
            continue;
        }
        if user_msg == "/quit" || user_msg == "/exit" {
            break;
        }
        if user_msg == "/reset" {
            engine.reset_state();
            pos = 0;
            history.clear();
            is_first_turn = true;
            eprintln!("[context cleared]");
            continue;
        }

        let turn_text = if is_first_turn {
            is_first_turn = false;
            Tokenizer::format_chat_prompt(args.system.as_deref(), user_msg, args.thinking)
        } else if args.thinking {
            format!("<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n")
        } else {
            format!(
                "<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        };
        let turn_tokens = tok.encode(&turn_text);
        if pos + turn_tokens.len() >= args.max_ctx {
            eprintln!("[context full ({}/{}), type /reset]", pos, args.max_ctx);
            continue;
        }

        let t_prefill = Instant::now();
        let logits = engine.prefill_from(&turn_tokens, pos);
        pos += turn_tokens.len();
        history.extend_from_slice(&turn_tokens);
        let first_tok = sampler.sample_with_history(logits, &history);
        let prefill_s = t_prefill.elapsed().as_secs_f64();

        let t_decode = Instant::now();
        let mut generated = 0usize;
        let mut utf8_buf: Vec<u8> = Vec::new();
        let mut pending: VecDeque<u32> = VecDeque::new();
        pending.push_back(first_tok);
        while generated < args.max_tokens {
            let Some(cur_tok) = pending.pop_front() else {
                break;
            };
            if tok.is_eos(cur_tok) {
                break;
            }
            utf8_buf.extend_from_slice(&tok.decode_token_bytes(cur_tok));
            if let Ok(s) = std::str::from_utf8(&utf8_buf) {
                print!("{s}");
                let _ = stdout.flush();
                utf8_buf.clear();
            }
            generated += 1;
            history.push(cur_tok);

            if generated >= args.max_tokens || pos >= args.max_ctx {
                break;
            }
            if pending.is_empty() {
                if engine.mtp_enabled() {
                    let res = engine.speculative_step(cur_tok, pos, sampler, &history, |t| {
                        tok.is_eos(t)
                    });
                    pos += res.accepted + 1;
                    pending.extend(res.tokens);
                } else {
                    let logits = engine.forward(cur_tok, pos);
                    pending.push_back(sampler.sample_with_history(logits, &history));
                    pos += 1;
                }
            }
        }
        if !utf8_buf.is_empty() {
            print!("{}", String::from_utf8_lossy(&utf8_buf));
            let _ = stdout.flush();
        }
        println!();

        let decode_s = t_decode.elapsed().as_secs_f64();
        let close_toks = tok.encode("<|im_end|>\n");
        if pos + close_toks.len() < args.max_ctx {
            let _ = engine.prefill_from(&close_toks, pos);
            pos += close_toks.len();
            history.extend_from_slice(&close_toks);
        }

        let tg_tps = generated.saturating_sub(1) as f64 / decode_s.max(1e-9);
        eprintln!(
            "[{:.1} tok/s | prefill {} tok in {:.2}s | ctx {}/{}]",
            tg_tps,
            turn_tokens.len(),
            prefill_s,
            pos,
            args.max_ctx
        );
    }
    Ok(())
}
