export interface DiffToken {
  word: string;
  kind: "same" | "changed";
}

/**
 * Computes a lightweight LCS word-level diff so fine-tuned Hinglish corrections
 * stand out cleanly against the Base Whisper transcript.
 */
export function computeWordDiff(baseText: string, targetText: string): DiffToken[] {
  const baseWords = baseText
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  const targetWords = targetText.trim().split(/\s+/).filter(Boolean);

  if (targetWords.length === 0) return [];
  if (baseWords.length === 0) {
    return targetWords.map((word) => ({ word, kind: "changed" }));
  }

  const m = baseWords.length;
  const n = targetWords.length;
  const dp: number[][] = Array.from({ length: m + 1 }, () =>
    new Array<number>(n + 1).fill(0)
  );

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cleanT = targetWords[j - 1].toLowerCase().replace(/[^\w]/g, "");
      const cleanB = baseWords[i - 1].replace(/[^\w]/g, "");
      if (cleanB && cleanB === cleanT) {
        dp[i][j] = dp[i - 1][j - 1] + 1;
      } else {
        dp[i][j] = Math.max(dp[i - 1][j], dp[i][j - 1]);
      }
    }
  }

  // Backtrack to tag which target words align with base words
  const matched = new Array<boolean>(n).fill(false);
  let i = m;
  let j = n;
  while (i > 0 && j > 0) {
    const cleanT = targetWords[j - 1].toLowerCase().replace(/[^\w]/g, "");
    const cleanB = baseWords[i - 1].replace(/[^\w]/g, "");
    if (cleanB && cleanB === cleanT) {
      matched[j - 1] = true;
      i--;
      j--;
    } else if (dp[i - 1][j] >= dp[i][j - 1]) {
      i--;
    } else {
      j--;
    }
  }

  return targetWords.map((word, idx) => ({
    word,
    kind: matched[idx] ? "same" : "changed",
  }));
}
