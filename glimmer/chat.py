"""Chat with the engine: text <-> token ids around `glimmer`, which keeps the conversation on the card.

    python glimmer/chat.py --effort low -- build/glimmer --model Muse-Glimmer-1.5-30B --draft Muse-Glimmer-1.5-30B-assistant --temp 1 -n 4096
"""
import argparse
import subprocess

from transformers import AutoTokenizer

EOT = "<|eot|>"


def turns(tok, effort):
    """-> f(text): the ids to send; the system message goes only in front of the first turn"""
    first = [True]

    def ids(text):
        s = tok.apply_chat_template([dict(role="user", content=text)], add_generation_prompt=True, reasoning_effort=effort, tokenize=False)
        if not first[0]:
            s = s.split(EOT, 1)[1]
        first[0] = False
        return tok(s, add_special_tokens=False)["input_ids"]
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("engine", nargs="+")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.engine[a.engine.index("--model") + 1])
    ids, eot = turns(tok, a.effort), tok.convert_tokens_to_ids(EOT)
    p = subprocess.Popen(a.engine, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    cut = False                                                          # the last reply ran into -n: close it
    while True:
        try:
            text = input("\n> ")
        except EOFError:
            break
        p.stdin.write(" ".join(map(str, [eot] * cut + ids(text))) + "\n")
        p.stdin.flush()
        out, word, shown = [], "", ""
        while (ch := p.stdout.read(1)) not in ("\n", ""):
            if ch != " ":
                word += ch
                continue
            out.append(int(word))
            word = ""
            now = tok.decode(out, skip_special_tokens=True)
            if not now.endswith("\ufffd"):                               # half a character: wait for the rest
                print(now[len(shown):], end="", flush=True)
                shown = now
        if not out:
            raise SystemExit("the engine stopped")
        cut = out[-1] != eot
        print()


if __name__ == "__main__":
    main()
