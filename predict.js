// Same TF-IDF + linear SVM steps as scikit-learn, in the browser.
function wordTerms(text) {
  const w = text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [];
  return w.concat(w.slice(1).map((x, i) => w[i] + " " + x));
}
function charTerms(text) {
  const out = [];
  for (const word of text.toLowerCase().split(/\s+/).filter(Boolean)) {
    const c = Array.from(" " + word + " ");
    for (let n = 3; n <= 5; n++) {
      out.push(c.slice(0, n).join(""));
      for (let i = 1; i + n <= c.length; i++) out.push(c.slice(i, i + n).join(""));
      if (c.length <= n) break;
    }
  }
  return out;
}
function part(terms, table) {
  const counts = new Map();
  for (const t of terms) if (Object.hasOwn(table, t)) counts.set(t, (counts.get(t) || 0) + 1);
  const vals = [...counts].map(([t, n]) => [t, (1 + Math.log(n)) * table[t][0], table[t][1]]);
  const norm = Math.hypot(...vals.map(v => v[1])) || 1;
  return vals.map(([t, x, w]) => [t, (x / norm) * w]);
}
// Hand-written warning signs, for scam styles the training data misses.
const SIGNS = [
  ["asks for an amount of money", /\b(need|want|give|lend|send)\b[^.?!]{0,30}(\d[\d,]*\s*(dollars?|rupees?|rs\b|inr\b|usd\b)|(₹|\$|\brs\.?\s?)\d)/i],
  ["quotes an OTP", /\botp\s*(is|:)\s*\d/i],
  ["asks you to send money", /\b(send|transfer|pay|deposit)\b[^.?!]{0,40}(\b(money|rupees?|rs\.?|inr|dollars?|fees?|amount)\b|₹|\$)/i],
  ["asks for an OTP, PIN or password", /\b(share|send|tell|give|enter)\b[^.?!]{0,30}\b(otp|pin|cvv|password)\b/i],
  ["threatens to block or disconnect something", /\b(blocked|suspended|disconnected|deactivated)\b/i],
  ["claims to be royalty or offers an inheritance", /\b(prince|princess|inheritance|next of kin)\b/i],
];
const warnings = text => SIGNS.filter(([, re]) => re.test(text)).map(([why]) => why);

function clean(text) {
  return text.toLowerCase()
    .replace(/<url>|(?:https?:\/\/|www\.)\S+|\b[\w-]+\.(?:com|in|ly|co|net|org)\b(?:\/\S*)?/g, " linktoken ")
    .replace(/<phone_number>|\d{7,}/g, " numtoken ")
    .replace(/<[a-z_]+>/g, " ");
}
function predict(text, model) {
  const t = clean(text);
  const words = part(wordTerms(t), model.word);
  const chars = part(charTerms(t), model.char);
  const score = [...words, ...chars].reduce((s, v) => s + v[1], model.intercept);
  const clues = words.filter(v => v[1] > 0.02).filter(v => !/(linktoken|numtoken)/.test(v[0])).sort((a, b) => b[1] - a[1]).slice(0, 5).map(v => v[0]);
  return { spam: score > 0, score, clues, signs: warnings(text) };
}
if (typeof module !== "undefined") module.exports = predict;
