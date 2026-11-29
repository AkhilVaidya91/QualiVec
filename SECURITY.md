# Security Policy

## Supported versions

QualiVec is in early development. Security fixes are applied to the latest release only.

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |
| < 0.1   | :x:                |

## Reporting a vulnerability

**Please do not report security vulnerabilities through public GitHub issues, discussions, or pull requests.**

Instead, report them privately using GitHub's private vulnerability reporting:

1. Go to the [Security tab](https://github.com/AkhilVaidya91/QualiVec/security) of this repository.
2. Click **Report a vulnerability**.
3. Fill in the advisory form.

Please include as much of the following as you can:

- The type of issue (e.g. arbitrary code execution, path traversal, credential exposure)
- The affected file(s), module(s), or part of the GUI application
- Steps to reproduce, ideally with a minimal proof of concept
- The potential impact of the issue

## What to expect

- You should receive an acknowledgement within **7 days**.
- We will investigate, keep you informed of progress, and may ask for more details.
- Once a fix is available, we will publish a security advisory and credit you, unless you prefer to remain anonymous.

## Scope notes

- **API keys:** QualiVec can use the Google Gemini API for embeddings. Never commit API keys to the repository or include them in bug reports. If you believe a key has been exposed, revoke it with the provider immediately.
- **GUI application:** The Streamlit app is meant to run locally or in a trusted environment. Do not expose it to the public internet without adding your own authentication.
- **Third-party models:** Embedding models downloaded from Hugging Face are third-party code and weights. Only use models from sources you trust.
