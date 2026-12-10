# Homebrew formula for lmq. This is the source of truth: scripts/release.sh copies it to Formula/lmq.rb in
# github.com/GAM3RG33K/homebrew-tap and sets `url` and `sha256` for each release. Edit everything else here.
#   brew install GAM3RG33K/tap/lmq
class Lmq < Formula
  desc "Local Qwen4-35B-A3B inference engine for 16 GB Apple silicon, with an OpenAI-compatible server"
  homepage "https://github.com/GAM3RG33K/LM-QWENT"
  url "https://github.com/GAM3RG33K/LM-QWENT/archive/refs/tags/v@VERSION@.tar.gz"
  sha256 "@SHA256@"
  license "MIT"
  head "https://github.com/GAM3RG33K/LM-QWENT.git", branch: "main"

  depends_on arch: :arm64
  depends_on :macos

  def install
    # the Metal shaders are compiled by the GPU driver at run time, so only the Xcode command line tools are needed to build
    system "make", "install", "PREFIX=#{prefix}", "VERSION=#{version}", "COMMIT=", "WARN=-Wall -Wextra"
  end

  def caveats
    <<~EOS
      lmq runs a 1-bit build of Qwen4-35B-A3B (about 22 GB, not included). Download it once:
        python3 #{opt_pkgshare}/download_tui.py ~/models/qwen4
      then run `lmq chat` (it asks for the folder once and remembers it).

      Coding tools: `lmq warm-up` reads each installed tool's system prompt ahead of time,
      `lmq launch pi|opencode|claude|codex` starts the server and the tool.
      Updates: `lmq update` (it uses Homebrew; `brew upgrade lmq` does the same).
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/lmq --version")
  end
end
