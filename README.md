# Prompt Engineering

A notebook-based learning path for prompt engineering with real provider calls. The notebooks use native LangChain chat adapters with [Groq](https://console.groq.com/docs) as the primary provider and [Mistral](https://docs.mistral.ai/) as the alternative. The concepts build progressively from prompt anatomy to structured outputs, ReAct-style tool use, guardrails, and prompt evaluation.

## Learning Objectives

By the end of this repository, you should be able to:

- Write zero-shot and few-shot prompts that separate role, task, context, and
  constraints.
- Extract structured data from unstructured text using schema-oriented prompt
  design and validation.
- Design prompts for multi-step reasoning with concise, inspectable final
  outputs, implementing a ReAct-style workflow for tasks requiring external
  information.
- Design guardrails that constrain LLM outputs to safe, on-topic responses,
  including content filtering, prompt-injection resistance, and PII detection.
- Evaluate candidate prompts against labeled cases and turn the results into
  an evidence-based improvement report.

## Learning Path

| File / Folder | Description |
|---|---|
| [**01 - Prompting Foundations**](01-prompting-foundations.ipynb) | Build prompt contracts, run zero-shot and few-shot prompts, and compare real provider responses. |
| [**02 - Structured Outputs**](02-structured-outputs.ipynb) | Use JSON-oriented prompting and Pydantic validation to turn model text into trustworthy data. |
| [**03 - Multi-Step Reasoning and ReAct**](03-multi-step-reasoning-and-react.ipynb) | Build an inspectable Reason–Act–Observe loop with local tools and provider calls. |
| [**04 - Guardrails and Safety**](04-guardrails-and-safety.ipynb) | Add pre-call and post-call checks for prompt injection, PII-like input, off-topic requests, and unsafe outputs. |
| [**05 - Prompt Evaluation**](05-prompt-evaluation.ipynb) | Evaluate candidate prompts against a small labeled dataset and write an evidence-based improvement report. |

### Additional Folders and Files

| File / Folder | Description |
|---|---|
| [**assets**](assets/) | Visual aids referenced in the repository. |
| [**.env.example**](.env.example) | Provider configuration template. |
| [**pyproject.toml**](pyproject.toml) | Project configuration and dependencies. |
| [**uv.lock**](uv.lock) | Dependency lock file. |

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer
and Python 3.13.17 or a newer 3.13 patch release, as defined in
[`.python-version`](.python-version).

> [!NOTE]
> Throughout these steps, text in angle brackets like `<repo-name>` is a
  **placeholder**. Replace it, including the `< >` brackets, with your own
  value. For example, `cd <repo-name>` becomes `cd mle-prompt-engineering`.

### 1. Create the Repository from the Template

Click **Use this template** on GitHub.

When creating the repository:

- Set yourself as the **Owner**
- Choose a repository name
- Disable **Include all branches**
- Click **Create repository**

> [!IMPORTANT]
> If you are working in pairs or groups, only **one person** should complete this step.

---

### 2. Add Collaborators (Pairs/Groups Only)

If working with teammates:

1. Open the repository on GitHub
2. Go to **Settings → Collaborators**
3. Add your teammates as collaborators
4. Share the repository link with your team

Teammates should accept the invitation before continuing.

---

### 3. Clone the Repository

Copy the SSH URL from the **Code** button on GitHub, then run:

```bash
git clone <copied-ssh-url>
```

The copied SSH URL will look like `git@github.com:<your-username>/<repo-name>.git`.

---

### 4. Move into the Project Folder and Install Dependencies

This installs all dependencies and creates a virtual environment in `.venv/`.

```bash
cd <repo-name>
uv sync
```

---

### 5. Set Up Environment Variables

Copy the example file and fill in your API keys:

```bash
cp .env.example .env
```

Open `.env` and set `LLM_PROVIDER` to `groq`, `mistral`, `openrouter`, `google` or `openai`, then add the matching key:

- **Groq (primary):** Create a key at [console.groq.com/keys](https://console.groq.com/keys) and set `GROQ_API_KEY`.
- **Mistral (alternative):** Create a key following the [Mistral API key documentation](https://docs.mistral.ai/admin/security-access/api-keys) and set `MISTRAL_API_KEY`.
- **OpenRouter (optional):** Set `OPENROUTER_API_KEY`. The default `google/gemma-4-26b-a4b-it:free` uses `openrouter/free` as a server-side backup, configurable with `OPENROUTER_FALLBACK_MODEL`. Free accounts currently share [50 requests/day across free models](https://openrouter.ai/pricing).
- **Google AI Studio (optional):** Set `LLM_PROVIDER=google`, `GOOGLE_API_KEY` and `GOOGLE_MODEL=gemma-4-26b-a4b-it` for direct [Gemma access](https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api), independent of OpenRouter. Free [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) vary by project and model; use only non-sensitive exercise data on the free tier.
- **OpenAI (optional, paid):** Set `LLM_PROVIDER=openai`, `OPENAI_API_KEY` and `OPENAI_MODEL=gpt-6-luna` for direct [OpenAI access](https://developers.openai.com/api/docs/models/gpt-6-luna). API usage is paid; reasoning is disabled to keep the sampling settings compatible.

The notebooks run in dry-run mode without a key, but real provider calls require one.

> [!CAUTION]
> Never commit `.env`. It is git-ignored because environment files often hold secrets. Only `.env.example`, with placeholder or default values, belongs in the repository.

---

### 6. Open the Repository in VS Code

> [!NOTE]
> Make sure you open VS Code from the project root so it automatically detects the environment created by `uv sync`.

Launch VS Code in the project root folder:

```bash
code .
```

Then open a notebook and select the Python environment created by `uv sync` as the kernel.

## API Usage Notes

Live calls have a 30-second timeout, no automatic retries and a 1,024-token output limit. Empty or incomplete responses are rejected. Provider errors remain visible; they are not replaced with simulated answers.

- Provider free tiers, rate limits, model names, and billing rules can change.
  Check the provider console before running large evaluations.
- Notebook 05 reads `MAX_EVAL_CASES` from `.env` so you can limit token use
  while testing.
- `init_chat_model` selects the native adapter while the same prompts and
  validation run for every provider. OpenRouter's backup may answer with a
  different compatible free model; record the model that actually answered.
  The selected model must support the requested JSON mode or structured outputs.

## Professional Tooling Context

The notebooks use thin chat adapters so prompt and validation mechanics stay visible. In
production, the same patterns often map to provider and framework features:

- JSON mode, structured outputs, and function calling for schema-constrained
  responses.
- Frameworks such as LangChain and PydanticAI for tool routing and
  orchestration.
- Guardrail services or policy engines for safety checks.
- Evaluation tools such as Promptfoo and LangSmith for regression testing and
  observability.
