mod cpu_moe;
#[cfg(feature = "cuda")]
mod cuda_ctx;
#[cfg(feature = "cuda")]
mod cuda_engine;
mod qwen35_moe;

#[cfg(feature = "cuda")]
use cuda_engine::Qwen35MoECudaEngine;
use kkama_core::engine::{InferenceEngine, SpecStepResult};
use kkama_core::gguf::GgufFile;
use kkama_core::sampler::Sampler;
use kkama_core::server::{ServerConfig, serve};
use kkama_core::tokenizer::Tokenizer;
use qwen35_moe::{Qwen35MoEConfig, Qwen35MoECpuEngine, inspect_gguf};
use std::collections::VecDeque;
use std::io::{self, Write};
use std::time::Instant;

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
    inspect: bool,
    self_test: bool,
    force_cpu: bool,
    host: String,
    port: u16,
    vram_mb: usize,
    vram_reserve_mb: usize,
    threads: Option<usize>,
    spec_k: usize,
}

fn parse_args() -> Args {
    let mut args = Args {
        model: String::new(),
        model_name: None,
        prompt: "What is 2+2?".to_string(),
        system: None,
        max_tokens: 256,
        max_ctx: 16384,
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
        inspect: false,
        self_test: false,
        force_cpu: false,
        host: "127.0.0.1".to_string(),
        port: 8080,
        vram_mb: 7500,
        vram_reserve_mb: 384,
        threads: None,
        spec_k: 4,
    };

    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "-m" | "--model" => {
                i += 1;
                args.model = argv[i].clone();
            }
            "--name" => {
                i += 1;
                args.model_name = Some(argv[i].clone());
            }
            "-p" | "--prompt" => {
                i += 1;
                args.prompt = argv[i].clone();
            }
            "-s" | "--system" => {
                i += 1;
                args.system = Some(argv[i].clone());
            }
            "-n" | "--max-tokens" => {
                i += 1;
                args.max_tokens = argv[i].parse().expect("invalid --max-tokens");
            }
            "-c" | "--ctx" => {
                i += 1;
                args.max_ctx = argv[i].parse().expect("invalid --ctx");
            }
            "--temp" => {
                i += 1;
                args.temp = Some(argv[i].parse().expect("invalid --temp"));
            }
            "--top-k" => {
                i += 1;
                args.top_k = Some(argv[i].parse().expect("invalid --top-k"));
            }
            "--top-p" => {
                i += 1;
                args.top_p = Some(argv[i].parse().expect("invalid --top-p"));
            }
            "--repeat-penalty" => {
                i += 1;
                args.repeat_penalty = argv[i].parse().expect("invalid --repeat-penalty");
            }
            "--repeat-last-n" => {
                i += 1;
                args.repeat_last_n = argv[i].parse().expect("invalid --repeat-last-n");
            }
            "--seed" => {
                i += 1;
                args.seed = argv[i].parse().expect("invalid --seed");
            }
            "--think" => args.thinking = true,
            "--raw" => args.raw = true,
            "--chat" => args.chat = true,
            "--serve" => args.serve = true,
            "--inspect" => args.inspect = true,
            "--self-test" => args.self_test = true,
            "--cpu" => args.force_cpu = true,
            "--host" => {
                i += 1;
                args.host = argv[i].clone();
            }
            "--port" => {
                i += 1;
                args.port = argv[i].parse().expect("invalid --port");
            }
            "--vram-mb" => {
                i += 1;
                args.vram_mb = argv[i].parse().expect("invalid --vram-mb");
            }
            "--vram-reserve-mb" => {
                i += 1;
                args.vram_reserve_mb = argv[i].parse().expect("invalid --vram-reserve-mb");
            }
            "-t" | "--threads" => {
                i += 1;
                args.threads = Some(argv[i].parse().expect("invalid --threads"));
            }
            "--spec" => {
                i += 1;
                args.spec_k = argv[i].parse().expect("invalid --spec");
            }
            "--no-spec" => {
                args.spec_k = 0;
            }
            "-h" | "--help" => {
                println!(
                    "kkama-cuda — Hybrid CUDA + DDR5 MoE engine for Qwen3.6/3.5-35B-A3B\n\
                     \n\
                     Usage: kkama-cuda -m <model.gguf> [OPTIONS]\n\
                     \n\
                     Options:\n\
                       -m, --model <PATH>           Path to qwen35moe GGUF file\n\
                           --inspect                Print GGUF metadata, tensor quants & 8GB VRAM plan\n\
                           --self-test              Run CUDA vs Verify/Rollback/Prefill/CPU-F32 parity checks\n\
                           --serve                  Start OpenAI-compatible HTTP/SSE server\n\
                           --host <IP>              Server bind address (default: 127.0.0.1)\n\
                           --port <PORT>            Server port (default: 8080)\n\
                    --chat                   Interactive terminal chat\n\
                            --name <NAME>          Friendly model name advertised by --serve\n\
                                                  (default: GGUF general.name)\n\
                        --cpu                    Force pure-CPU reference backend\n\
                       -p, --prompt <TEXT>          Single-shot prompt\n\
                       -s, --system <TEXT>          System prompt\n\
                       -n, --max-tokens <N>         Max generated tokens (default: 256)\n\
                       -c, --ctx <N>                Context window size (default: 16384)\n\
                       -t, --threads <N>            CPU worker threads (default: physical/rayon default)\n\
                           --spec <K>               Lossless prompt-lookup speculative draft length (default: 4, 0=off)\n\
                           --no-spec                Disable speculative decoding\n\
                           --vram-reserve-mb <MB>   Free VRAM headroom to keep (default: 384)\n\
                           --vram-mb <MB>           VRAM budget for --inspect planner (default: 7500)\n\
                           --temp <F>               Sampling temperature (0 = greedy)\n\
                           --top-k <N>              Top-k sampling\n\
                           --top-p <F>              Top-p nucleus sampling\n\
                           --think                  Enable <think> reasoning block\n\
                           --raw                    Send raw prompt without chat template"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown argument: {other} (try --help)");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    if args.model.is_empty() {
        eprintln!("Error: -m <model.gguf> is required (try --help)");
        std::process::exit(1);
    }

    args
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = parse_args();

    if let Some(t) = args.threads {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global();
    }

    let t0 = Instant::now();
    let gguf = GgufFile::open(&args.model)?;

    if args.inspect {
        return inspect_gguf(&gguf, args.max_ctx, args.vram_mb);
    }

    let cfg = Qwen35MoEConfig::from_gguf(&gguf)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let file_gb = gguf.file_bytes().len() as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "[kkama-cuda] loaded {} ({:.2} GiB, {}: {}L [{} GDN + {} attn], {} exp x {}, hidden={}) in {:.1} ms",
        args.model,
        file_gb,
        cfg.model_name,
        cfg.n_layers,
        cfg.num_recurrent_layers(),
        cfg.num_full_attn_layers(),
        cfg.expert_count,
        cfg.expert_used_count,
        cfg.hidden_size,
        t0.elapsed().as_secs_f64() * 1000.0
    );

    let temp = args.temp.unwrap_or(cfg.default_temp);
    let top_k = args.top_k.unwrap_or(cfg.default_top_k);
    let top_p = args.top_p.unwrap_or(cfg.default_top_p);

    #[cfg(feature = "cuda")]
    if !args.force_cpu {
        let t_init = Instant::now();
        let mut engine = Qwen35MoECudaEngine::new(
            &gguf,
            cfg,
            args.max_ctx,
            args.vram_reserve_mb,
            args.spec_k,
        )?;
        if args.self_test {
            return engine.run_self_test(&gguf, &tok);
        }
        return dispatch_engine(
            &mut engine,
            &tok,
            &args,
            temp,
            top_k,
            top_p,
            t_init,
            Some(&|e: &Qwen35MoECudaEngine| format!(" | {}", e.profile_summary())),
        );
    }

    if args.self_test {
        return Err("--self-test requires the CUDA backend (build with --features cuda and omit --cpu)".to_string());
    }

    let t_init = Instant::now();
    let mut engine = Qwen35MoECpuEngine::new(&gguf, cfg, args.max_ctx)?;
    dispatch_engine(&mut engine, &tok, &args, temp, top_k, top_p, t_init, None)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_engine<E: InferenceEngine>(
    engine: &mut E,
    tok: &Tokenizer,
    args: &Args,
    temp: f32,
    top_k: usize,
    top_p: f32,
    t_init: Instant,
    extra_stat: Option<&dyn Fn(&E) -> String>,
) -> Result<(), String> {
    if args.serve {
        // Wrap mutable reference in a forwarding adapter so `serve` owns the engine handle
        struct RefEngine<'r, E>(&'r mut E);
        impl<'r, E: InferenceEngine> InferenceEngine for RefEngine<'r, E> {
            fn model_id(&self) -> &str {
                self.0.model_id()
            }
            fn device_name(&self) -> &str {
                self.0.device_name()
            }
            fn state_ram_mb(&self) -> f64 {
                self.0.state_ram_mb()
            }
            fn is_recurrent(&self) -> bool {
                self.0.is_recurrent()
            }
            fn reset_state(&mut self) {
                self.0.reset_state();
            }
            fn prefill_prefix_no_logits(&mut self, tokens: &[u32], start_pos: usize) {
                self.0.prefill_prefix_no_logits(tokens, start_pos);
            }
            fn save_checkpoint_slot(
                &self,
                tokens: &[u32],
                slot: &mut Option<kkama_core::engine::RecurrentCheckpoint>,
            ) {
                self.0.save_checkpoint_slot(tokens, slot);
            }
            fn restore_checkpoint(&mut self, ckpt: &kkama_core::engine::RecurrentCheckpoint) {
                self.0.restore_checkpoint(ckpt);
            }
            fn prefill_from(&mut self, tokens: &[u32], start_pos: usize) -> &[f32] {
                self.0.prefill_from(tokens, start_pos)
            }
            fn forward(&mut self, token: u32, pos: usize) -> &[f32] {
                self.0.forward(token, pos)
            }
            fn mtp_draft_k(&self) -> usize {
                self.0.mtp_draft_k()
            }
            fn speculative_step(
                &mut self,
                anchor_tok: u32,
                pos: usize,
                sampler: &mut Sampler,
                history: &[u32],
                is_eos: &dyn Fn(u32) -> bool,
            ) -> SpecStepResult {
                self.0
                    .speculative_step(anchor_tok, pos, sampler, history, is_eos)
            }
        }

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
            mtp_draft_k: engine.mtp_draft_k(),
            model_name: args.model_name.clone().or_else(|| {
                engine
                    .model_id()
                    .strip_prefix("../")
                    .map(str::to_string)
            }),
        };
        return serve(RefEngine(engine), tok, scfg, t_init);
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
        return run_chat(engine, tok, args, &mut sampler, t_init);
    }

    let formatted = if args.raw {
        args.prompt.clone()
    } else {
        Tokenizer::format_chat_prompt(args.system.as_deref(), &args.prompt, args.thinking)
    };
    let prompt_tokens = tok.encode(&formatted);
    if prompt_tokens.is_empty() {
        return Err("prompt encoded to 0 tokens".into());
    }
    if prompt_tokens.len() + args.max_tokens > args.max_ctx {
        return Err(format!(
            "prompt ({}) + max_tokens ({}) exceeds --ctx ({})",
            prompt_tokens.len(),
            args.max_tokens,
            args.max_ctx
        ));
    }

    eprintln!(
        "[kkama-cuda] backend={} state={:.0} MB (ctx={}) init={:.1} ms | prompt_tokens={} max_tokens={}",
        engine.device_name(),
        engine.state_ram_mb(),
        args.max_ctx,
        t_init.elapsed().as_secs_f64() * 1000.0,
        prompt_tokens.len(),
        args.max_tokens
    );

    let t_prefill = Instant::now();
    let logits = engine.prefill_from(&prompt_tokens, 0);
    let mut history = prompt_tokens.clone();
    let first_tok = sampler.sample_with_history(logits, &history);
    let prefill_s = t_prefill.elapsed().as_secs_f64();

    let t_decode = Instant::now();
    let mut pos = prompt_tokens.len();
    let mut generated = 0usize;
    let mut utf8_buf = Vec::new();
    let mut stdout = io::stdout();
    let mut pending: VecDeque<u32> = VecDeque::new();
    pending.push_back(first_tok);
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    let mut spec_steps = 0usize;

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
            if engine.mtp_enabled() && generated + 1 < args.max_tokens {
                let res = engine.speculative_step(cur_tok, pos, &mut sampler, &history, &|t| {
                    tok.is_eos(t)
                });
                total_drafted += res.drafted;
                total_accepted += res.accepted;
                if res.drafted > 0 {
                    spec_steps += 1;
                }
                pos += res.accepted + 1;
                pending.extend(res.tokens);
            } else {
                let logits = engine.forward(cur_tok, pos);
                pos += 1;
                pending.push_back(sampler.sample_with_history(logits, &history));
            }
        }
    }
    if !utf8_buf.is_empty() {
        print!("{}", String::from_utf8_lossy(&utf8_buf));
        let _ = stdout.flush();
    }
    println!();

    let decode_s = t_decode.elapsed().as_secs_f64();
    let pp_tps = prompt_tokens.len() as f64 / prefill_s.max(1e-9);
    let tg_tps = generated.saturating_sub(1) as f64 / decode_s.max(1e-9);
    let spec_stat = if total_drafted > 0 {
        format!(
            " | spec: accept={}/{} ({:.0}%, {:.2} tok/spec-step)",
            total_accepted,
            total_drafted,
            100.0 * total_accepted as f64 / total_drafted as f64,
            (total_accepted + spec_steps) as f64 / spec_steps.max(1) as f64
        )
    } else {
        String::new()
    };
    let extra = extra_stat.map(|f| f(engine)).unwrap_or_default();
    eprintln!(
        "[kkama-cuda] prefill: {} tok in {:.2}s ({:.2} tok/s) | decode: {} tok in {:.2}s ({:.2} tok/s){spec_stat}{extra}",
        prompt_tokens.len(),
        prefill_s,
        pp_tps,
        generated,
        decode_s,
        tg_tps
    );

    Ok(())
}

fn run_chat<E: InferenceEngine>(
    engine: &mut E,
    tok: &Tokenizer,
    args: &Args,
    sampler: &mut Sampler,
    t_init: Instant,
) -> Result<(), String> {
    eprintln!(
        "[kkama-cuda] chat mode | backend={} state={:.0} MB (ctx={}) init={:.1} ms",
        engine.device_name(),
        engine.state_ram_mb(),
        args.max_ctx,
        t_init.elapsed().as_secs_f64() * 1000.0
    );
    eprintln!("[kkama-cuda] commands: /reset, /quit");

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut pos = 0usize;
    let mut history = Vec::new();
    let mut is_first_turn = true;

    loop {
        print!("\n> ");
        let _ = stdout.flush();
        let mut line = String::new();
        if stdin.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let msg = line.trim();
        if msg.is_empty() {
            continue;
        }
        if msg == "/quit" || msg == "/exit" {
            break;
        }
        if msg == "/reset" {
            engine.reset_state();
            pos = 0;
            history.clear();
            is_first_turn = true;
            eprintln!("[context cleared]");
            continue;
        }

        let turn_text = if is_first_turn {
            is_first_turn = false;
            Tokenizer::format_chat_prompt(args.system.as_deref(), msg, args.thinking)
        } else if args.thinking {
            format!("<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>\n")
        } else {
            format!(
                "<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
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
        let mut utf8_buf = Vec::new();
        let mut pending: VecDeque<u32> = VecDeque::new();
        pending.push_back(first_tok);
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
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
                if engine.mtp_enabled() && generated + 1 < args.max_tokens {
                    let res = engine.speculative_step(cur_tok, pos, sampler, &history, &|t| {
                        tok.is_eos(t)
                    });
                    total_drafted += res.drafted;
                    total_accepted += res.accepted;
                    pos += res.accepted + 1;
                    pending.extend(res.tokens);
                } else {
                    let logits = engine.forward(cur_tok, pos);
                    pos += 1;
                    pending.push_back(sampler.sample_with_history(logits, &history));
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
            engine.prefill_prefix_no_logits(&close_toks, pos);
            pos += close_toks.len();
            history.extend_from_slice(&close_toks);
        }

        let tg_tps = generated.saturating_sub(1) as f64 / decode_s.max(1e-9);
        let spec_stat = if total_drafted > 0 {
            format!(
                " | spec {}/{} ({:.0}%)",
                total_accepted,
                total_drafted,
                100.0 * total_accepted as f64 / total_drafted as f64
            )
        } else {
            String::new()
        };
        eprintln!(
            "[{:.1} tok/s | prefill {} tok in {:.2}s{spec_stat} | ctx {}/{}]",
            tg_tps,
            turn_tokens.len(),
            prefill_s,
            pos,
            args.max_ctx
        );
    }

    Ok(())
}
