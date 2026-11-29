"""Etapa 8: análise dos resultados (todas as respostas com números).

Lê o gabarito e os mesmos results/preds_*.csv do avaliador e gera:
  results/analise.json   números usados no relatório e nos slides
  results/analise.md     versão legível
  results/figuras/vies_por_competencia.png
  results/figuras/erro_por_tamanho.png

Perguntas respondidas:
  a) qual modelo tem menor MAE e maior QWK; em qual competência cada um mais erra;
     intervalos de confiança (bootstrap) e comparação pareada entre modelos;
  b) viés: média prevista − média real (MariTalk é mais severo ou mais generoso?);
  c) redações de maior erro em cada modelo (para leitura qualitativa);
  d) truncamento: o erro é maior nas redações com mais de 512 tokens?
  e) limitações quantificadas (temas repetidos, desbalanceamento, falhas, custo).

Uso (na raiz do repositório):  python src/analise.py
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from avaliacao import CORES, NOMES_MODELOS, avaliar_arquivos, resumo  # noqa: E402
from utils import ALVOS, COMPETENCIAS as C, NOTAS_VALIDAS, SEED  # noqa: E402

N_BOOT = 1000


# ============================================================ a) desempenho
def qwk(y, p):
    return float(cohen_kappa_score(y, p, weights="quadratic")) if len(set(y) | set(p)) > 1 else 0.0


def bootstrap(juntados, n_boot=N_BOOT, seed=SEED):
    """IC 95% do QWK médio (c1–c5) e do QWK do total, reamostrando redações.

    As mesmas reamostras são usadas para todos os modelos, o que permite a
    comparação pareada: fração das reamostras em que o modelo A supera o B.
    """
    rng = np.random.default_rng(seed)
    n = len(next(iter(juntados.values())))
    idx = [rng.integers(0, n, n) for _ in range(n_boot)]
    amostras = {}
    for nome, m in juntados.items():
        y = {a: m[f"{a}_real"].to_numpy() for a in ALVOS}
        p = {a: m[f"{a}_prev"].to_numpy() for a in ALVOS}
        medio, tot = [], []
        for ix in idx:
            medio.append(np.mean([qwk(y[c][ix], p[c][ix]) for c in C]))
            tot.append(qwk(y["total"][ix], p["total"][ix]))
        amostras[nome] = {"qwk_medio": np.array(medio), "qwk_total": np.array(tot)}
    ic = {nome: {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                 for k, v in s.items()} for nome, s in amostras.items()}
    pares = {}
    nomes = list(juntados)
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            pares[f"{a}>{b}"] = {k: float((amostras[a][k] > amostras[b][k]).mean())
                                 for k in ["qwk_medio", "qwk_total"]}
    return ic, pares


def desempenho(tabela):
    qwk_l, mae_l = resumo(tabela, "QWK"), resumo(tabela, "MAE")
    nomes = {NOMES_MODELOS.get(m, m): m for m in dict.fromkeys(tabela["modelo"])}
    qwk_l.index = [nomes[i] for i in qwk_l.index]
    mae_l.index = [nomes[i] for i in mae_l.index]
    reais = [m for m in qwk_l.index if m != "trivial"]     # o trivial tem QWK 0 por construção
    return {
        "melhor_qwk_medio": qwk_l.loc[reais, "média c1–c5"].idxmax(),
        "melhor_qwk_total": qwk_l.loc[reais, "total"].idxmax(),
        "melhor_mae_medio": mae_l["média c1–c5"].idxmin(),
        "melhor_mae_total": mae_l["total"].idxmin(),
        "pior_competencia_qwk": {m: qwk_l.loc[m, C].astype(float).idxmin() for m in reais},
        "melhor_competencia_qwk": {m: qwk_l.loc[m, C].astype(float).idxmax() for m in reais},
        "qwk": qwk_l.round(4).to_dict(orient="index"),
        "mae": mae_l.round(2).to_dict(orient="index"),
    }


# ============================================================ b) viés
def vies(juntados):
    out = {}
    for nome, m in juntados.items():
        out[nome] = {a: {"media_real": float(m[f"{a}_real"].mean()),
                         "media_prev": float(m[f"{a}_prev"].mean()),
                         "vies": float((m[f"{a}_prev"] - m[f"{a}_real"]).mean()),
                         "frac_abaixo": float((m[f"{a}_prev"] < m[f"{a}_real"]).mean()),
                         "frac_acima": float((m[f"{a}_prev"] > m[f"{a}_real"]).mean()),
                         "desvio_prev": float(m[f"{a}_prev"].std()),
                         "desvio_real": float(m[f"{a}_real"].std())}
                     for a in ALVOS}
    return out


def vies_por_faixa(juntados, gab):
    """Viés no total por faixa da nota real: regressão à média aparece aqui."""
    faixas = [(0, 400), (400, 600), (600, 800), (800, 1001)]
    out = {}
    for nome, m in juntados.items():
        out[nome] = {}
        for lo, hi in faixas:
            sel = (m["total_real"] >= lo) & (m["total_real"] < hi)
            if sel.any():
                out[nome][f"{lo}-{min(hi, 1000)}"] = {
                    "n": int(sel.sum()),
                    "vies_total": float((m.loc[sel, "total_prev"] - m.loc[sel, "total_real"]).mean())}
    return out


# ============================================================ c) maiores erros
def maiores_erros(juntados, gab, justificativas, k=3):
    info = gab.set_index("id")
    out = {}
    for nome, m in juntados.items():
        m = m.assign(erro=(m["total_prev"] - m["total_real"]))
        top = m.reindex(m["erro"].abs().sort_values(ascending=False).index).head(k)
        linhas = []
        for _, r in top.iterrows():
            t = info.loc[r["id"], "texto"]
            item = {"id": r["id"], "tema": info.loc[r["id"], "tema"],
                    "real": {a: int(r[f"{a}_real"]) for a in ALVOS},
                    "previsto": {a: int(r[f"{a}_prev"]) for a in ALVOS},
                    "erro_total": int(r["erro"]),
                    "n_tokens": int(info.loc[r["id"], "n_tokens"]),
                    "n_palavras": len(t.split()), "n_paragrafos": t.count("\n") + 1,
                    "inicio": t[:400]}
            if nome == "maritalk" and r["id"] in justificativas:
                item["justificativas_maritalk"] = justificativas[r["id"]]
            linhas.append(item)
        out[nome] = linhas
    return out


# ============================================================ d) truncamento e tamanho
def tamanho(juntados, gab):
    ntok = gab.set_index("id")["n_tokens"]
    out = {}
    for nome, m in juntados.items():
        t = m["id"].map(ntok)
        grupos = {"<=512": t <= 512, ">512": t > 512}
        out[nome] = {g: {"n": int(s.sum()),
                         "mae_total": float((m.loc[s, "total_prev"] - m.loc[s, "total_real"]).abs().mean()),
                         "mae_medio": float(np.mean([(m.loc[s, f"{c}_prev"] - m.loc[s, f"{c}_real"]).abs().mean()
                                                     for c in C])),
                         "qwk_total": qwk(m.loc[s, "total_real"], m.loc[s, "total_prev"]),
                         "media_real_total": float(m.loc[s, "total_real"].mean())}
                     for g, s in grupos.items()}
    return out


# ============================================================ e) limitações
def limitacoes(gab, raiz):
    est = json.loads((raiz / "results" / "estatisticas_dados.json").read_text(encoding="utf-8"))
    out = {"frac_teste_tema_visto_no_treino": est["temas"]["frac_teste_com_tema_do_treino"],
           "temas_treino": est["temas"]["treino"], "temas_teste": est["temas"]["teste"],
           "frac_teste_maior_512": float((gab["n_tokens"] > 512).mean()),
           "distribuicao_teste": {c: {str(v): float((gab[c] == v).mean()) for v in NOTAS_VALIDAS} for c in C},
           "frac_teste_c_extremas_0_40_200": {c: float(gab[c].isin([0, 40, 200]).mean()) for c in C}}
    resumo_mt = raiz / "results" / "maritalk_resumo.json"
    if resumo_mt.exists():
        r = json.loads(resumo_mt.read_text(encoding="utf-8"))
        out["maritalk"] = {k: r[k] for k in ["n", "ok", "falhas", "taxa_falha", "tokens_entrada",
                                              "tokens_saida", "custo_estimado_rs"]}
        out["maritalk"]["custo_por_redacao_rs"] = r["custo_estimado_rs"] / max(r["ok"], 1)
    treino = raiz / "results" / "bertimbau_treino.json"
    if treino.exists():
        t = json.loads(treino.read_text(encoding="utf-8"))
        out["bertimbau_treino"] = {k: t.get(k) for k in ["duracao_treino_s", "gpu", "melhor_qwk_medio_dev"]}
    return out


def notas_zero(juntados):
    """Redações com total real 0 (provavelmente anuladas): nenhum modelo as reconhece?"""
    out = {}
    for nome, m in juntados.items():
        z = m["total_real"] == 0
        out[nome] = {"n_real_zero": int(z.sum()),
                     "media_prevista_nos_zeros": float(m.loc[z, "total_prev"].mean()) if z.any() else None,
                     "acertou_zero": int((m.loc[z, "total_prev"] == 0).sum()),
                     "previu_zero_total": int((m["total_prev"] == 0).sum())}
    return out


def concordancia(juntados):
    """Concordância entre pares de modelos no total (QWK entre as previsões)."""
    nomes = [n for n in juntados if n != "trivial"]
    return {f"{a}~{b}": qwk(juntados[a]["total_prev"], juntados[b]["total_prev"])
            for i, a in enumerate(nomes) for b in nomes[i + 1:]}


# ============================================================ figuras
def figuras(v, tam, pasta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nomes = [n for n in v if n != "trivial"]
    rot = lambda n: NOMES_MODELOS.get(n, n)  # noqa: E731

    fig, ax = plt.subplots(figsize=(8, 3.6))
    larg = 0.8 / len(nomes)
    for i, n in enumerate(nomes):
        xs = np.arange(len(C)) + (i - (len(nomes) - 1) / 2) * larg
        b = ax.bar(xs, [v[n][c]["vies"] for c in C], larg, label=rot(n), color=CORES.get(n))
        ax.bar_label(b, fmt="%+.0f", fontsize=7, padding=1)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(range(len(C)), [c.upper() for c in C])
    ax.set_ylabel("previsto − real (pontos)")
    ax.set_title("Viés médio por competência (negativo = mais severo que os humanos)")
    ax.legend(fontsize=8, frameon=False)
    plt.tight_layout(); plt.savefig(pasta / "vies_por_competencia.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for i, n in enumerate(nomes):
        xs = np.arange(2) + (i - (len(nomes) - 1) / 2) * larg
        b = ax.bar(xs, [tam[n][g]["mae_total"] for g in ["<=512", ">512"]], larg,
                   label=rot(n), color=CORES.get(n))
        ax.bar_label(b, fmt="%.0f", fontsize=7, padding=1)
    g = next(iter(tam.values()))
    ax.set_xticks(range(2), [f"≤ 512 tokens (n={g['<=512']['n']})", f"> 512 tokens (n={g['>512']['n']})"])
    ax.set_ylabel("MAE da nota total")
    ax.set_title("Erro por tamanho da redação")
    ax.legend(fontsize=8, frameon=False)
    plt.tight_layout(); plt.savefig(pasta / "erro_por_tamanho.png", dpi=200); plt.close(fig)


# ============================================================ relatório legível
def markdown(r):
    rot = lambda n: NOMES_MODELOS.get(n, n)  # noqa: E731
    d, v, L = r["desempenho"], r["vies"], []
    L.append(f"# Análise dos resultados (teste, n = {r['n']})\n")
    L.append("## a) Desempenho\n")
    L.append(f"- Maior QWK médio c1–c5: **{rot(d['melhor_qwk_medio'])}**; maior QWK no total: "
             f"**{rot(d['melhor_qwk_total'])}**.")
    L.append(f"- Menor MAE médio c1–c5: **{rot(d['melhor_mae_medio'])}**; menor MAE no total: "
             f"**{rot(d['melhor_mae_total'])}**.")
    for n, c in d["pior_competencia_qwk"].items():
        L.append(f"- {rot(n)}: pior competência {c.upper()} (QWK {d['qwk'][n][c]:.3f}), "
                 f"melhor {d['melhor_competencia_qwk'][n].upper()} "
                 f"(QWK {d['qwk'][n][d['melhor_competencia_qwk'][n]]:.3f}).")
    L.append("\nIC 95% (bootstrap, 1000 reamostras):\n")
    L.append("| modelo | QWK médio | IC 95% | QWK total | IC 95% |\n|---|---|---|---|---|")
    for n, ic in r["ic95"].items():
        L.append(f"| {rot(n)} | {d['qwk'][n]['média c1–c5']:.3f} | [{ic['qwk_medio'][0]:.3f}, "
                 f"{ic['qwk_medio'][1]:.3f}] | {d['qwk'][n]['total']:.3f} | "
                 f"[{ic['qwk_total'][0]:.3f}, {ic['qwk_total'][1]:.3f}] |")
    L.append("\nComparação pareada (fração das reamostras em que A > B):\n")
    for par, f in r["pareado"].items():
        a, b = par.split(">")
        L.append(f"- {rot(a)} > {rot(b)}: QWK médio {f['qwk_medio']:.3f} · QWK total {f['qwk_total']:.3f}")
    L.append("\n## b) Viés (previsto − real)\n")
    L.append("| modelo | " + " | ".join(a.upper() for a in ALVOS) + " | média prevista (total) | média real |")
    L.append("|---" * (len(ALVOS) + 3) + "|")
    for n, x in v.items():
        L.append(f"| {rot(n)} | " + " | ".join(f"{x[a]['vies']:+.1f}" for a in ALVOS)
                 + f" | {x['total']['media_prev']:.1f} | {x['total']['media_real']:.1f} |")
    L.append("\nViés no total por faixa da nota real:\n")
    for n, fx in r["vies_por_faixa"].items():
        L.append(f"- {rot(n)}: " + " · ".join(f"{k} (n={x['n']}): {x['vies_total']:+.0f}" for k, x in fx.items()))
    L.append("\nDesvio-padrão do total previsto vs real (compressão para a média):\n")
    for n, x in v.items():
        L.append(f"- {rot(n)}: {x['total']['desvio_prev']:.1f} vs {x['total']['desvio_real']:.1f}")
    L.append("\n## c) Maiores erros no total\n")
    for n, itens in r["maiores_erros"].items():
        if n == "trivial":
            continue
        L.append(f"### {rot(n)}\n")
        for it in itens:
            L.append(f"- `{it['id']}` · tema: {it['tema']} · real {it['real']['total']} → previsto "
                     f"{it['previsto']['total']} (erro {it['erro_total']:+d}) · {it['n_palavras']} palavras, "
                     f"{it['n_paragrafos']} parágrafos, {it['n_tokens']} tokens")
            L.append(f"  - real: " + ", ".join(f"{c.upper()} {it['real'][c]}" for c in C)
                     + " · previsto: " + ", ".join(f"{c.upper()} {it['previsto'][c]}" for c in C))
            L.append(f"  - início: \"{it['inicio'][:200].replace(chr(10), ' / ')}...\"")
        L.append("")
    L.append("## d) Tamanho e truncamento (512 tokens)\n")
    L.append("| modelo | MAE total ≤512 | MAE total >512 | MAE médio ≤512 | MAE médio >512 |\n|---|---|---|---|---|")
    for n, t in r["tamanho"].items():
        L.append(f"| {rot(n)} | {t['<=512']['mae_total']:.1f} | {t['>512']['mae_total']:.1f} | "
                 f"{t['<=512']['mae_medio']:.1f} | {t['>512']['mae_medio']:.1f} |")
    g = next(iter(r["tamanho"].values()))
    L.append(f"\nNota real média: ≤512 → {g['<=512']['media_real_total']:.1f}; "
             f">512 → {g['>512']['media_real_total']:.1f}.\n")
    L.append("## Concordância entre modelos (QWK entre previsões do total)\n")
    for par, q in r["concordancia"].items():
        a, b = par.split("~")
        L.append(f"- {rot(a)} × {rot(b)}: {q:.3f}")
    L.append("\n## Redações com nota total 0 (provavelmente anuladas)\n")
    for n, z in r["notas_zero"].items():
        if n == "trivial":
            continue
        L.append(f"- {rot(n)}: {z['n_real_zero']} redações com total 0 no teste; média prevista "
                 f"{z['media_prevista_nos_zeros']:.0f}; acertou o zero em {z['acertou_zero']}; "
                 f"previu total 0 em {z['previu_zero_total']} redações do teste.")
    lim = r["limitacoes"]
    L.append("\n## e) Limitações\n")
    L.append(f"- Temas: {lim['frac_teste_tema_visto_no_treino']:.0%} das redações de teste têm tema visto no treino.")
    L.append(f"- Truncamento: {lim['frac_teste_maior_512']:.1%} das redações de teste passam de 512 tokens.")
    L.append("- Desbalanceamento (fração do teste com nota 0, 40 ou 200): "
             + ", ".join(f"{c.upper()} {x:.1%}" for c, x in lim["frac_teste_c_extremas_0_40_200"].items()))
    if "maritalk" in lim:
        mt = lim["maritalk"]
        L.append(f"- MariTalk: {mt['falhas']} falhas em {mt['n']} ({mt['taxa_falha']:.1%}); custo R$ "
                 f"{mt['custo_estimado_rs']:.2f} (R$ {mt['custo_por_redacao_rs']:.4f} por redação).")
    return "\n".join(L) + "\n"


# ============================================================ principal
def main(argv=None):
    ap = argparse.ArgumentParser(description="Análise dos resultados (Etapa 8).")
    ap.add_argument("--gabarito", default="data/test.csv")
    ap.add_argument("--preds", nargs="+", default=["results/preds_*.csv"])
    ap.add_argument("--saida", default="results/analise.json")
    ap.add_argument("--figuras", default="results/figuras")
    a = ap.parse_args(argv)

    raiz = Path(__file__).resolve().parents[1]
    gab = pd.read_csv(a.gabarito)
    arquivos = sorted({f for p in a.preds for f in glob.glob(p)})
    tabela, juntados = avaliar_arquivos(gab, arquivos)

    just = {}
    arq_j = raiz / "results" / "maritalk_justificativas.jsonl"
    if arq_j.exists():
        for linha in arq_j.read_text(encoding="utf-8").splitlines():
            if linha.strip():
                o = json.loads(linha)
                just[o["id"]] = o.get("justificativas")

    ic, pares = bootstrap(juntados)
    v = vies(juntados)
    tam = tamanho(juntados, gab)
    r = {"n": len(gab), "modelos": list(juntados), "desempenho": desempenho(tabela),
         "ic95": ic, "pareado": pares, "vies": v, "vies_por_faixa": vies_por_faixa(juntados, gab),
         "maiores_erros": maiores_erros(juntados, gab, just), "tamanho": tam,
         "concordancia": concordancia(juntados), "notas_zero": notas_zero(juntados),
         "limitacoes": limitacoes(gab, raiz)}

    saida = Path(a.saida)
    saida.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    saida.with_suffix(".md").write_text(markdown(r), encoding="utf-8")
    pasta = Path(a.figuras)
    pasta.mkdir(parents=True, exist_ok=True)
    figuras(v, tam, pasta)
    print(markdown(r))
    print(f"Salvo: {saida}, {saida.with_suffix('.md')}, {pasta}/vies_por_competencia.png, "
          f"{pasta}/erro_por_tamanho.png")


if __name__ == "__main__":
    main()
