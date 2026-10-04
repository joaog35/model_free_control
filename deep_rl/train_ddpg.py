"""Treinamento DDPG do Van der Pol em horizonte finito ou infinito."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import numpy as np
import torch

from ddpg_fun import (
    AgenteDDPG,
    ConfiguracaoDDPG,
    ReplayBuffer,
    RuidoOrnsteinUhlenbeck,
    escolher_dispositivo,
)


ModoHorizonte = Literal["finito", "infinito"]


class VanDerPolControlado:
    """Ambiente do Van der Pol controlado, integrado por RK4.

    x1_ponto = x2
    x2_ponto = mu*(1-x1^2)*x2 - x1 + u

    O ambiente nao decide sozinho se uma transicao e terminal. Essa decisao
    pertence ao laço de treinamento, pois depende do modo de horizonte.
    """

    def __init__(self, dt: float = 0.02, mu: float = 1.0, seed: int = 0) -> None:
        if dt <= 0.0:
            raise ValueError("dt deve ser positivo")

        self.dt = dt
        self.mu = mu
        self.rng = np.random.default_rng(seed)
        self.estado = np.zeros(2, dtype=np.float32)

        self.Q = np.diag([2.0, 2.0]).astype(np.float32)
        self.R = 1.0

    def resetar(self, estado_inicial: Optional[np.ndarray] = None) -> np.ndarray:
        if estado_inicial is None:
            estado_inicial = self.rng.uniform(-2.0, 2.0, size=2)
            #estado_inicial = np.array([.5,-.5])
        self.estado = np.asarray(estado_inicial, dtype=np.float32).copy()
        return self.estado.copy()

    def _dinamica(self, estado: np.ndarray, acao: float) -> np.ndarray:
        x1, x2 = estado
        return np.array(
            [x2, self.mu * (1.0 - x1**2) * x2 - x1 + acao],
            dtype=np.float32,
        )

    def passo(self, acao: np.ndarray) -> Tuple[np.ndarray, float]:
        u = float(np.asarray(acao).reshape(-1)[0])
        x = self.estado

        # Custo de estagio que aproxima a integral de tempo continuo.
        custo = float(x @ self.Q @ x + self.R * u**2)
        recompensa = -custo*self.dt

        h = self.dt
        k1 = self._dinamica(x, u)
        k2 = self._dinamica(x + 0.5 * h * k1, u)
        k3 = self._dinamica(x + 0.5 * h * k2, u)
        k4 = self._dinamica(x + h * k3, u)
        self.estado = (
            x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        ).astype(np.float32)

        return self.estado.copy(), recompensa


def treinar_van_der_pol(
    episodios: int,
    passos_por_episodio: int,
    seed: int,
    dispositivo: torch.device,
    horizonte: ModoHorizonte = "infinito",
    gamma: float = 1.0,
    dt: float = 0.01,
    mu: float = 0.15,
) -> AgenteDDPG:
    """Treina o agente nos modos de horizonte finito ou infinito.

    Em ``finito``, o ultimo passo de cada episodio recebe ``done=True`` e o
    alvo de Bellman nao faz bootstrap nessa transicao.

    Em ``infinito``, ``passos_por_episodio`` apenas limita cada bloco de coleta;
    todas as transicoes recebem ``done=False`` e preservam o bootstrap.
    """

    if episodios <= 0:
        raise ValueError("episodios deve ser positivo")
    if passos_por_episodio <= 0:
        raise ValueError("passos_por_episodio deve ser positivo")
    if horizonte not in ("finito", "infinito"):
        raise ValueError("horizonte deve ser 'finito' ou 'infinito'")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma deve estar no intervalo [0, 1]")

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    ambiente = VanDerPolControlado(dt=dt, mu=mu, seed=seed)
    cfg = ConfiguracaoDDPG(gamma=gamma)
    agente = AgenteDDPG(
        dimensao_estado=2,
        acao_minima=[-4.0],
        acao_maxima=[4.0],
        configuracao=cfg,
        dispositivo=dispositivo,
    )
    replay = ReplayBuffer(
        capacidade=cfg.capacidade_replay,
        dimensao_estado=2,
        dimensao_acao=1,
        seed=seed,
    )

    # O ruido e medido nas mesmas unidades da acao. dt=1 significa um passo
    # do processo OU por amostra do controlador.
    ruido_ou = RuidoOrnsteinUhlenbeck(
        dimensao=1,
        seed=seed + 1,
        theta=0.15,
        sigma=.5,
        dt=1.0,
    )
    rng = np.random.default_rng(seed + 2)

    passos_aleatorios = 1_000
    iniciar_atualizacoes = 1_000
    total_passos = 0
    ultimas_metricas: Dict[str, float] = {}
    horizonte_finito = horizonte == "finito"

    print(
        f"Horizonte: {horizonte} | gamma={gamma:g} | "
        f"duracao de cada episodio/bloco={passos_por_episodio * dt:g} s"
    )
    if not horizonte_finito and gamma == 1.0:
        print(
            "Aviso: gamma=1 em horizonte infinito exige retorno "
            "nao descontado finito e pode dificultar o aprendizado do critico."
        )

    for episodio in range(1, episodios + 1):
        estado = ambiente.resetar()
        ruido_ou.resetar()
        retorno = 0.0

        for step in range(passos_por_episodio):
            if total_passos < passos_aleatorios:
                acao = rng.uniform(
                    agente.acao_minima,
                    agente.acao_maxima,
                ).astype(np.float32)
            else:
                acao = agente.agir(estado, ruido=ruido_ou.amostrar())

            proximo_estado, recompensa = ambiente.passo(acao)

            ultimo_passo = step + 1 == passos_por_episodio
            done = horizonte_finito and ultimo_passo

            replay.adicionar(
                estado,
                acao,
                recompensa,
                proximo_estado,
                done,
            )
            estado = proximo_estado
            retorno += recompensa
            total_passos += 1

            if (
                total_passos >= iniciar_atualizacoes
                and len(replay) >= cfg.tamanho_lote
            ):
                ultimas_metricas = agente.atualizar(replay)

        if episodio == 1 or episodio % 10 == 0:
            perdas = ""
            if ultimas_metricas:
                perdas = (
                    f" | L_critico={ultimas_metricas['perda_critico']:.4g}"
                    f" | L_ator={ultimas_metricas['perda_ator']:.4g}"
                )
            print(
                f"Episodio {episodio:4d} | retorno={retorno:9.3f}{perdas}"
            )

    return agente


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Treina DDPG no Van der Pol com escolha de horizonte finito "
            "ou infinito."
        )
    )
    parser.add_argument("--episodios", type=int, default=100)
    parser.add_argument(
        "--passos",
        type=int,
        default=500,
        help=(
            "Passos do horizonte finito ou tamanho de cada bloco de coleta "
            "no horizonte infinito."
        ),
    )
    parser.add_argument(
        "--horizonte",
        choices=("finito", "infinito"),
        default="infinito",
        help=(
            "No modo finito, o ultimo passo recebe done=True; no infinito, "
            "o fim do bloco e apenas uma truncagem."
        ),
    )
    parser.add_argument("--gamma", type=float, default=.99)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--mu", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument(
        "--dispositivo",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--salvar",
        type=Path,
        default="ddpg_vdp.pt",
        help="Caminho opcional para salvar o checkpoint .pt.",
    )
    args = parser.parse_args()

    dispositivo = escolher_dispositivo(args.dispositivo)
    print(f"Dispositivo: {dispositivo}")
    agente = treinar_van_der_pol(
        episodios=args.episodios,
        passos_por_episodio=args.passos,
        seed=args.seed,
        dispositivo=dispositivo,
        horizonte=args.horizonte,
        gamma=args.gamma,
        dt=args.dt,
        mu=args.mu,
    )

    if args.salvar is not None:
        args.salvar.parent.mkdir(parents=True, exist_ok=True)
        agente.salvar(args.salvar)
        print(f"Checkpoint salvo em: {args.salvar}")


if __name__ == "__main__":
    main()