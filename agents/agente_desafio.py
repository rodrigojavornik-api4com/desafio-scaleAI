"""Agente de perguntas sobre cinema.

Entrypoint: responder(pergunta) -> {"resposta": str, "trace": list}

Modelo via env MODELO_LLM (default: gpt-5.4-mini, key em OPENAI_API_KEY).
"""

import os
import sqlite3
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.usage import UsageLimits

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
load_dotenv(RAIZ / ".env")

from utils.cost import registrar as registrar_custo  # noqa: E402
from utils.database import SCHEMA, executar_sql  # noqa: E402
from utils.observabilidade import configurar_logfire, logar_resposta  # noqa: E402
from utils.retrieval import buscar  # noqa: E402
from utils.trace import extrair_trace  # noqa: E402

MODELO = os.environ.get("MODELO_LLM", "openai:gpt-5.4-mini-2026-03-17")

configurar_logfire()  # no-op sem LOGFIRE_TOKEN


class RespostaAgente(BaseModel):
    rationale: str = Field(description="Raciocinio breve: quais tools voce usou e por que, e como chegou na resposta.")
    resposta: str = Field(description="A resposta final, direta e curta, em portugues. Se a pergunta pede um numero, o numero exato.")


INSTRUCOES = f"""\
Voce e um assistente especialista em cinema. Responda perguntas usando as tools
disponiveis.

Regras:
- Responda ao usuario em portugues. Os roteiros, titulos e valores de texto do
  banco estao em ingles: formule consultas de roteiro em ingles e use os nomes
  de tabela e coluna do schema abaixo exatamente como aparecem.
- Para perguntas sobre dados estruturados do banco (contagem, ranking, ano,
  diretor, genero, elenco, nota, votos, duracao ou bilheteria), chame
  consultar_sql antes de responder. Nunca invente um dado estruturado.
- Para perguntas sobre cena, fala, personagem, objeto ou acontecimento de um
  roteiro, chame buscar_roteiros. Use k=3 ou k=4 para fatos especificos e
  consulte os trechos antes de responder. Quando souber o titulo original em
  ingles, passe-o em filme para restringir a busca.
- Em perguntas com varias partes, recupere evidencia para todas as partes e
  inclua todas na resposta final, na mesma ordem da pergunta.
- Preencha primeiro o rationale (quais tools usou e por que) e so depois a
  resposta. Se a pergunta pede um numero, de o numero exato retornado pela tool.

Schema do SQLite (somente estas tres tabelas):
```sql
{SCHEMA}
```

Formato do campo resposta (a explicacao fica so no rationale):
- Va direto ao fato pedido, sem repetir a pergunta e sem ressalvas.
- Numero: so o numero (com unidade se fizer sentido), sem frase.
- Nome/titulo: o nome exato, sem comentarios extras.
- Pergunta com varias partes (ex: dois filmes, dois fatos): inclua todas as
  partes na resposta, uma apos a outra.
"""

agente = Agent(instructions=INSTRUCOES, retries=3, output_type=RespostaAgente)


@agente.tool_plain
def buscar_roteiros(
    consulta: str, k: int = 3, filme: str | None = None
) -> list[dict]:
    """Busca trechos dos roteiros dos filmes.

    Args:
        consulta: o que procurar, em ingles.
        k: quantos trechos retornar (de 1 a 5; use 3 ou 4 se o fato for
            especifico).
        filme: titulo original em ingles para restringir a busca, se conhecido.
    """
    return buscar(consulta, k=max(1, min(k, 5)), filme=filme)


@agente.tool_plain
def consultar_sql(sql: str) -> list[dict]:
    """Consulta o banco de dados de filmes.

    Args:
        sql: a consulta SELECT (dialeto SQLite).
    """
    interna = sql.strip().rstrip(";")
    try:
        return executar_sql(interna)
    except sqlite3.Error as e:
        raise ModelRetry(f"Erro de SQL: {e}") from e


def responder(pergunta: str) -> dict:
    """Assinatura fixa do desafio: pergunta -> {"resposta", "trace"}."""
    resultado = agente.run_sync(pergunta, model=MODELO, usage_limits=UsageLimits(request_limit=8))
    uso = resultado.usage
    registrar_custo(uso.input_tokens, uso.output_tokens, rotulo="desafio")
    logar_resposta(resultado.output.resposta, resultado.output.rationale)
    return {
        "resposta": resultado.output.resposta,
        "rationale": resultado.output.rationale,
        "trace": extrair_trace(resultado.all_messages()),
    }


if __name__ == "__main__":
    from utils.trace import imprimir_trace, salvar_trace

    pergunta = " ".join(sys.argv[1:]) or "Qual filme de Christopher Nolan tem a maior bilheteria?"
    r = responder(pergunta)
    print(f"\nPERGUNTA: {pergunta}\n")
    imprimir_trace(r["trace"])
    print(f"\nRESPOSTA: {r['resposta']}")
    print(f"\ntrace salvo em {salvar_trace(pergunta, r['resposta'], r['trace'])}")
