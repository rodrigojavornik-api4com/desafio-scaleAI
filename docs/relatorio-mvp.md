# Relatorio do MVP

## Resultado selecionado

| Versao | Mini | Teste completo | Tools/q (teste) |
| --- | ---: | ---: | ---: |
| Baseline | 10/28 (35,7%) | 23/84 (27,4%) | 1,0 |
| v1 | 18/28 (64,3%) | 58/84 (69,0%) | 2,8 |
| v2 (selecionada) | 20/28 (71,4%) | 63/84 (75,0%) | 2,7 |

Os resultados e traces de cada execucao estao preservados em
`resultados/baseline/`, `traces/baseline/`, `resultados/candidatos/` e
`traces/candidatos/`.

## Mudancas da v2

- Corrigido o avaliador local para aceitar perguntas sem o campo opcional
  `categoria`.
- Aumentado o limite de requisicoes por pergunta de 3 para 8. O baseline tinha
  56 falhas por `UsageLimitExceeded`.
- Incluido o schema SQLite nas instrucoes e regras de roteamento entre SQL e
  roteiros.
- `consultar_sql` agora devolve todas as linhas permitidas pelo limite seguro
  do banco, em vez de apenas a primeira.
- `buscar_roteiros` respeita `k`, aceita filtro opcional por filme e limita o
  numero de resultados a cinco.
- A recuperacao combina busca vetorial com coincidencia lexical quando o filme
  esta identificado. Isso recupera detalhes literais sem trocar o modelo de
  embedding nem reconstruir o indice.

## Conformidade

O modelo `openai:gpt-5.4-mini-2026-03-17`, o embedding
`BAAI/bge-small-en-v1.5` e a assinatura publica `responder(pergunta)` foram
preservados. Nenhuma resposta foi codificada a partir do gabarito.
