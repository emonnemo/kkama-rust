use clap::Parser;

#[derive(Debug, Clone, Parser)]
#[command(
    name = "kkama-agent",
    version,
    about = "Interactive inline-TUI local coding agent (works with kkama-rust, llama-server, Ollama, and OpenAI-compatible APIs)"
)]
pub struct AgentArgs {
    /// OpenAI-compatible API base URL (http:// or https://)
    #[arg(
        long = "url",
        env = "OPENAI_API_BASE",
        default_value = "http://127.0.0.1:8080/v1"
    )]
    pub base_url: String,

    /// Model name (auto-detected from server if omitted)
    #[arg(short = 'm', long = "model", env = "KKAMA_MODEL")]
    pub model: Option<String>,

    /// API key sent as Bearer token
    #[arg(long = "api-key", env = "OPENAI_API_KEY", default_value = "local")]
    pub api_key: String,

    /// Run a single prompt non-interactively and exit
    #[arg(short = 'p', long = "prompt")]
    pub prompt: Option<String>,

    /// Sampling temperature
    #[arg(long = "temp", default_value_t = 0.2)]
    pub temp: f32,

    /// Maximum tokens to generate per LLM step
    #[arg(short = 'n', long = "max-tokens", default_value_t = 8192)]
    pub max_tokens: usize,

    /// Context window size (auto-detected from kkama-rust /health if omitted)
    #[arg(long = "max-ctx")]
    pub max_ctx: Option<usize>,

    /// Repetition penalty (sent to local servers)
    #[arg(long = "repeat-penalty", default_value_t = 1.05)]
    pub repeat_penalty: f32,

    /// Maximum tool-calling steps per user turn
    #[arg(long = "max-steps", default_value_t = 12)]
    pub max_steps: usize,

    /// Enable <think> reasoning mode on local servers
    #[arg(long = "think", default_value_t = false)]
    pub thinking: bool,

    /// Auto-approve all file edits and shell commands (Yolo mode)
    #[arg(short = 'y', long = "yes", alias = "auto", default_value_t = false)]
    pub auto_approve: bool,

    /// Resume the most recent saved session for this workspace
    #[arg(short = 'c', long = "continue", default_value_t = false)]
    pub continue_last: bool,

    /// Resume a saved session by ID prefix
    #[arg(long = "resume")]
    pub resume: Option<String>,

    /// Disable automatic conversation compaction when context reaches 85%
    #[arg(long = "no-auto-compact", default_value_t = false)]
    pub no_auto_compact: bool,

    /// Disable TUI mouse capture so the terminal handles native text selection directly
    #[arg(long = "no-mouse", default_value_t = false)]
    pub no_mouse: bool,
}
