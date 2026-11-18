import json
import os
import requests
import pandas as pd
from sklearn.model_selection import train_test_split

# ==============================================================================
# 1. CONFIGURAÇÕES (Ajuste aqui para o seu CSV)
# ==============================================================================
ARQUIVO_ENTRADA = "atendimento.csv"
SEPARADOR_ENTRADA = ","  # mude para ";" se o seu CSV bruto usar ponto e vírgula
COLUNA_TEXTO = "anamnese"  # nome da coluna com o texto original

# Lista exata dos K sintomas do seu notebook
SINTOMAS = [
    "febre",
    "tosse",
    "dispneia",
    "cefaleia",
    "vomito",
    "asma",
    "dor",
    "alergia",
    "sangramento",
    "hematoma",
]

MODELO_OLLAMA = "qwen2.5:3b" #"qwen2.5:7b" ou "llama3.1:8b", "gemma2:9b"
OLLAMA_URL = "http://localhost:11434/api/chat"
ARQUIVO_CHECKPOINT = "progresso_parcial.jsonl"

# ==============================================================================
# 2. PROMPT DE EXTRAÇÃO E ANONIMIZAÇÃO (Forçado em JSON)
# ==============================================================================
SYSTEM_PROMPT = f"""Você é um extrator clínico rigoroso focado em anonimização (LGPD) e rotulagem multi-label.
Analise o texto clínico fornecido e retorne EXCLUSIVAMENTE um objeto JSON válido com duas chaves: "relato" e "sintomas".

REGRAS PARA "relato":
1. Extraia APENAS informações clínicas (queixas, sintomas, duração relativa, intensidade e histórico clínico relevante).
2. REMOVA completamente qualquer dado identificável: nomes de pacientes, médicos ou hospitais, CPF, RG, prontuário, telefone, endereço, datas exatas (use duração relativa, ex.: "há 3 dias") ou códigos internos.
3. PADRONIZAÇÃO VOCABULAR (Normalização para TF-IDF):
   - Converta verbos conjugados, adjetivos, sinônimos clínicos, siglas e abreviações para substantivos canônicos no singular (ex.: "febril", "pirexia", "hipertermia" -> "febre"; "vomitou", "vômitos", "êmese" -> "vômito"; "dispneico", "falta de ar" -> "dispneia"; "dor de cabeça" -> "cefaleia").
   - Padronize qualquer negação clínica usando sempre a estrutura "sem <sintoma>" (ex.: "nega episódios eméticos" -> "sem vômito"; "afebril" -> "sem febre").
   - Expanda abreviações médicas comuns (ex.: "pct" -> "paciente", "c/" -> "com", "s/" -> "sem").
   - Sempre que possível, mapeie os sintomas para os mesmos termos usados na lista alvo.
4. Retorne uma única string limpa em letras minúsculas, sem quebras de linha e sem ponto e vírgula (;).

REGRAS PARA "sintomas":
Para CADA um dos sintomas desta lista exata: {json.dumps(SINTOMAS, ensure_ascii=False)}
Atribua ESTRITAMENTE um inteiro:
-  1 : sintoma explicitamente presente/relatado.
-  0 : sintoma explicitamente negado/descartado no texto.
- -1 : sintoma não mencionado ou informação inconclusiva (EM_BRANCO).
Nunca invente sintomas não respaldados pelo texto.

FORMATO DE SAÍDA OBRIGATÓRIO:
{{
  "relato": "texto clínico anonimizado aqui",
  "sintomas": {{
    {", ".join([f'"{s}": -1' for s in SINTOMAS])}
  }}
}}"""

# ==============================================================================
# 3. PROCESSAMENTO COM CHECKPOINT AUTOMÁTICO
# ==============================================================================
def chamar_llm_local(texto_bruto: str) -> dict:
    payload = {
        "model": MODELO_OLLAMA,
        "format": "json",  # garante saída 100% JSON sem texto fora de hora
        "options": {"temperature": 0.0},  # determinístico
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Registro clínico:\n{texto_bruto}"},
        ],
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
    resp.raise_for_status()
    conteudo = resp.json()["message"]["content"]
    return json.loads(conteudo)


def main():
    df = pd.read_csv(ARQUIVO_ENTRADA, sep=SEPARADOR_ENTRADA)
    df = df.dropna(subset=[COLUNA_TEXTO]).reset_index(drop=True)
    total = len(df)

    # Carrega o que já foi processado anteriormente (caso o script seja retomado)
    processados = {}
    if os.path.exists(ARQUIVO_CHECKPOINT):
        with open(ARQUIVO_CHECKPOINT, "r", encoding="utf-8") as f:
            for linha in f:
                item = json.loads(linha)
                processados[item["row_idx"]] = item

    print(f"Total de registros: {total} | Já processados: {len(processados)}")

    with open(ARQUIVO_CHECKPOINT, "a", encoding="utf-8") as f_out:
        for idx, row in df.iterrows():
            if idx in processados:
                continue

            texto_original = str(row[COLUNA_TEXTO]).strip()
            try:
                resultado = chamar_llm_local(texto_original)
                relato_limpo = str(resultado.get("relato", "")).replace(";", ",").replace("\n", " ").strip()
                sintomas_dict = resultado.get("sintomas", {})

                # Garante que todo sintoma esteja estritamente em {-1, 0, 1}
                rotulos_validados = {}
                for s in SINTOMAS:
                    val = sintomas_dict.get(s, -1)
                    rotulos_validados[s] = val if val in (-1, 0, 1) else -1

                registro = {
                    "row_idx": int(idx),
                    "relato": relato_limpo,
                    **rotulos_validados,
                }
                f_out.write(json.dumps(registro, ensure_ascii=False) + "\n")
                f_out.flush()
                processados[idx] = registro

                if (len(processados)) % 50 == 0 or len(processados) == total:
                    print(f"Progresso: {len(processados)}/{total} ({len(processados)/total:.1%})")

            except Exception as e:
                print(f"[AVISO] Falha na linha {idx}: {e}")

    # ==========================================================================
    # 4. MONTAGEM DOS ARQUIVOS FINAIS E SPLIT 70/30 DETERMINÍSTICO
    # ==========================================================================
    df_final = pd.DataFrame(sorted(processados.values(), key=lambda x: x["row_idx"]))
    df_final = df_final[df_final["relato"] != ""].reset_index(drop=True)
    df_final.insert(0, "id", range(1, len(df_final) + 1))

    idx_treino, idx_teste = train_test_split(
        df_final.index, test_size=0.30, random_state=42
    )
    df_final["split"] = "treino"
    df_final.loc[idx_teste, "split"] = "teste"

    # Arquivo 1: apenas entrada (sem gabarito)
    cols_entrada = ["id", "split", "relato"]
    df_final[cols_entrada].to_csv("entrada_modelo.csv", sep=";", index=False)

    # Arquivo 2: gabarito completo com matriz Y (-1, 0, 1)
    cols_gabarito = ["id", "split", "relato"] + SINTOMAS
    df_final[cols_gabarito].to_csv("gabarito.csv", sep=";", index=False)

    print("Concluído! Arquivos 'entrada_modelo.csv' e 'gabarito.csv' gerados com sucesso.")


if __name__ == "__main__":
    main()
