"""Implementacao DDPG com suporte a transicoes terminais.

A implementacao segue a arquitetura do artigo original de DDPG, sem a parte
de processamento de imagens:

* ator: estado -> 400 -> 300 -> acao;
* critico: estado -> 400, concatena a acao, -> 300 -> Q(s, a);
* replay buffer;
* redes-alvo atualizadas por Polyak averaging;
* ruido de Ornstein-Uhlenbeck para exploracao;
* batch normalization, como no artigo.

O replay buffer armazena o indicador ``done``. Em horizonte finito, a ultima
transicao recebe ``done=True`` e nao faz bootstrap. Em horizonte infinito, os
cortes usados para coleta recebem ``done=False`` e o bootstrap e preservado.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def escolher_dispositivo(nome: str = "auto") -> torch.device:
    """Escolhe CUDA quando disponivel; caso contrario, usa a CPU."""
    if nome == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(nome)


def inicializar_fan_in(camada: nn.Linear) -> None:
    """Inicializacao uniforme usada nas camadas internas do DDPG original."""
    limite = 1.0 / math.sqrt(camada.weight.size(1))
    nn.init.uniform_(camada.weight, -limite, limite)
    nn.init.uniform_(camada.bias, -limite, limite)


class Ator(nn.Module):
    """Politica deterministica a = mu(s | theta_mu)."""

    def __init__(
        self,
        dimensao_estado: int,
        acao_minima: Sequence[float],
        acao_maxima: Sequence[float],
    ) -> None:
        super().__init__()

        acao_minima_t = torch.as_tensor(acao_minima, dtype=torch.float32)
        acao_maxima_t = torch.as_tensor(acao_maxima, dtype=torch.float32)
        if acao_minima_t.shape != acao_maxima_t.shape:
            raise ValueError("acao_minima e acao_maxima devem ter a mesma forma")
        if not torch.all(acao_maxima_t > acao_minima_t):
            raise ValueError("Cada limite maximo deve ser maior que o minimo")

        # BatchNorm1d normaliza cada componente do estado no minibatch.
        self.origin_radius = 0.0
        self.centered_actor = False
        self.odd_actor = False
        self.register_buffer("reflection_sign", None, persistent=False)
        self.fixed_actor_bn = False
        self.norm_estado = nn.BatchNorm1d(dimensao_estado)
        self.fc1 = nn.Linear(dimensao_estado, 400)
        self.norm1 = nn.BatchNorm1d(400)
        self.fc2 = nn.Linear(400, 300)
        self.norm2 = nn.BatchNorm1d(300)
        self.saida = nn.Linear(300, acao_minima_t.numel())

        # Buffers acompanham o modulo e sao salvos no state_dict, mas nao sao
        # parametros treinados pelo otimizador.
        centro = (acao_maxima_t + acao_minima_t) / 2.0
        escala = (acao_maxima_t - acao_minima_t) / 2.0
        self.register_buffer("centro_acao", centro)
        self.register_buffer("escala_acao", escala)

        inicializar_fan_in(self.fc1)
        inicializar_fan_in(self.fc2)
        nn.init.uniform_(self.saida.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.saida.bias, -3e-3, 3e-3)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.fixed_actor_bn:
            for layer in (self.norm_estado, self.norm1, self.norm2):
                layer.eval()
        return self

    def logits(self, estado: Tensor) -> Tensor:
        x = self.norm_estado(estado)
        x = F.relu(self.norm1(self.fc1(x)))
        x = F.relu(self.norm2(self.fc2(x)))

        return self.saida(x)

    def forward(self, estado: Tensor) -> Tensor:
        if self.centered_actor or self.odd_actor:
            if self.odd_actor:
                mirror = -estado if self.reflection_sign is None else estado * self.reflection_sign
                logits, reflected = self.logits(torch.cat((estado, mirror))).chunk(2)
                difference = (logits - reflected) * .5
            else:
                logits = self.logits(torch.cat((estado, torch.zeros_like(estado[:1]))))
                difference = logits[:-1] - logits[-1:]
            at_origin = (estado == 0).all(dim=1, keepdim=True)
            # GEMM kernels can round duplicate rows differently. Enforce the
            # algebraic zero while preserving both logit derivatives.
            difference = torch.where(at_origin, difference - difference.detach(), difference)
            return self.escala_acao * torch.tanh(difference)

        # tanh produz valores em [-1, 1]; centro e escala convertem esses
        # valores para os limites fisicos de cada atuador.
        acao_normalizada = torch.tanh(self.logits(estado))
        acao = self.centro_acao + self.escala_acao * acao_normalizada
        if self.origin_radius:
            gate = (estado[:, :2].norm(dim=1, keepdim=True) / self.origin_radius).clamp(max=1.0)
            acao = gate * acao
        return acao


class Critico(nn.Module):
    """Aproxima a funcao de valor de acao Q(s, a | theta_Q)."""

    def __init__(self, dimensao_estado: int, dimensao_acao: int) -> None:
        super().__init__()

        self.fixed_input_scales = False
        self.norm_estado = nn.BatchNorm1d(dimensao_estado)
        self.fc_estado = nn.Linear(dimensao_estado, 400)
        self.norm_estado_oculto = nn.BatchNorm1d(400)

        # A acao entra somente na segunda camada, como no artigo.
        self.fc_conjunta = nn.Linear(400 + dimensao_acao, 300)
        self.saida_q = nn.Linear(300, 1)

        inicializar_fan_in(self.fc_estado)
        inicializar_fan_in(self.fc_conjunta)
        nn.init.uniform_(self.saida_q.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.saida_q.bias, -3e-3, 3e-3)

    def use_fixed_input_scales(self) -> None:
        self.norm_estado = nn.Identity()
        self.norm_estado_oculto = nn.Identity()
        self.fixed_input_scales = True

    def forward(self, estado: Tensor, acao: Tensor) -> Tensor:
        if self.fixed_input_scales:
            estado = estado / 2
            acao = acao / 4
        x = self.norm_estado(estado)
        x = F.relu(self.norm_estado_oculto(self.fc_estado(x)))
        x = torch.cat((x, acao), dim=1)
        x = F.relu(self.fc_conjunta(x))
        return self.saida_q(x)


class ReplayBuffer:
    """Memoria circular de transicoes (s, a, r, s_proximo, done)."""

    def __init__(
        self,
        capacidade: int,
        dimensao_estado: int,
        dimensao_acao: int,
        seed: int,
    ) -> None:
        self.capacidade = capacidade
        self.estados = np.empty(
            (capacidade, dimensao_estado), dtype=np.float32
        )
        self.acoes = np.empty((capacidade, dimensao_acao), dtype=np.float32)
        self.recompensas = np.empty((capacidade, 1), dtype=np.float32)
        self.terminais = np.empty((capacidade, 1), dtype=np.float32)
        self.proximos_estados = np.empty(
            (capacidade, dimensao_estado), dtype=np.float32
        )

        self.posicao = 0
        self.tamanho = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.tamanho

    def adicionar(
        self,
        estado: np.ndarray,
        acao: np.ndarray,
        recompensa: float,
        proximo_estado: np.ndarray,
        done: bool,
    ) -> None:
        self.estados[self.posicao] = estado
        self.acoes[self.posicao] = acao
        self.recompensas[self.posicao] = recompensa
        self.proximos_estados[self.posicao] = proximo_estado
        self.terminais[self.posicao] = float(done)

        self.posicao = (self.posicao + 1) % self.capacidade
        self.tamanho = min(self.tamanho + 1, self.capacidade)

    def amostrar(
        self, tamanho_lote: int, dispositivo: torch.device
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if self.tamanho < tamanho_lote:
            raise ValueError("O replay buffer ainda nao possui amostras suficientes")

        indices = self.rng.integers(0, self.tamanho, size=tamanho_lote)

        # as_tensor evita uma copia desnecessaria quando isso e possivel;
        # to(device) envia o lote para CPU ou GPU.
        estados = torch.as_tensor(self.estados[indices]).to(dispositivo)
        acoes = torch.as_tensor(self.acoes[indices]).to(dispositivo)
        recompensas = torch.as_tensor(self.recompensas[indices]).to(dispositivo)
        proximos_estados = torch.as_tensor(
            self.proximos_estados[indices]
        ).to(dispositivo)
        terminais = torch.as_tensor(self.terminais[indices]).to(dispositivo)
        return estados, acoes, recompensas, proximos_estados, terminais


class RuidoOrnsteinUhlenbeck:
    """Processo OU discretizado exatamente para uma determinada amostragem.

    Modelo continuo:
        dX_t = theta * (mu - X_t) dt + sigma dW_t.

    A discretizacao exata usada aqui e:
        X_{k+1} = mu + exp(-theta*dt)(X_k-mu) + desvio*N(0, I),
    onde desvio = sigma*sqrt((1-exp(-2*theta*dt))/(2*theta)).
    """

    def __init__(
        self,
        dimensao: int,
        seed: int,
        theta: float = 0.15,
        sigma: float = 1,
        mu: float = 0.0,
        dt: float = 1.0,
    ) -> None:
        if theta <= 0.0 or sigma < 0.0 or dt <= 0.0:
            raise ValueError("theta e dt devem ser positivos; sigma nao negativo")

        self.theta = theta
        self.sigma = sigma
        self.mu = np.full(dimensao, mu, dtype=np.float32)
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.estado = self.mu.copy()

        self.a = math.exp(-theta * dt)
        self.desvio = sigma * math.sqrt((1.0 - self.a**2) / (2.0 * theta))

    def resetar(self) -> None:
        self.estado = self.mu.copy()

    def amostrar(self) -> np.ndarray:
        normal = self.rng.standard_normal(self.estado.shape).astype(np.float32)
        self.estado = (
            self.mu + self.a * (self.estado - self.mu) + self.desvio * normal
        )
        return self.estado.copy()


@dataclass
class ConfiguracaoDDPG:
    gamma: float = 1
    tau: float = 1e-3
    taxa_ator: float = 1e-4
    taxa_critico: float = 1e-3
    regularizacao_critico: float = 1e-2
    tamanho_lote: int = 64
    capacidade_replay: int = 1_000_000


class AgenteDDPG:
    def __init__(
        self,
        dimensao_estado: int,
        acao_minima: Sequence[float],
        acao_maxima: Sequence[float],
        configuracao: ConfiguracaoDDPG,
        dispositivo: torch.device,
    ) -> None:
        self.cfg = configuracao
        self.dispositivo = dispositivo

        acao_minima_np = np.asarray(acao_minima, dtype=np.float32)
        acao_maxima_np = np.asarray(acao_maxima, dtype=np.float32)
        self.acao_minima = acao_minima_np
        self.acao_maxima = acao_maxima_np
        dimensao_acao = acao_minima_np.size

        self.ator = Ator(
            dimensao_estado, acao_minima_np, acao_maxima_np
        ).to(dispositivo)
        self.critico = Critico(dimensao_estado, dimensao_acao).to(dispositivo)

        # deepcopy cria redes com a mesma arquitetura e com os mesmos pesos.
        self.ator_alvo = copy.deepcopy(self.ator).to(dispositivo)
        self.critico_alvo = copy.deepcopy(self.critico).to(dispositivo)
        self.ator_alvo.requires_grad_(False)
        self.critico_alvo.requires_grad_(False)

        # As redes-alvo somente fazem inferencia. Para BatchNorm isso significa
        # usar as medias e variancias moveis copiadas das redes principais.
        self.ator_alvo.eval()
        self.critico_alvo.eval()

        self.otimizador_ator = torch.optim.Adam(
            self.ator.parameters(), lr=configuracao.taxa_ator
        )
        self.otimizador_critico = torch.optim.Adam(
            self.critico.parameters(),
            lr=configuracao.taxa_critico,
            weight_decay=configuracao.regularizacao_critico,
        )

    def agir(
        self, estado: np.ndarray, ruido: Optional[np.ndarray] = None
    ) -> np.ndarray:
        estado_t = torch.as_tensor(
            estado, dtype=torch.float32, device=self.dispositivo
        ).unsqueeze(0)

        # BatchNorm nao pode estimar estatisticas com uma unica amostra. Em
        # eval(), ela usa as estatisticas moveis aprendidas nos minibatches.
        estava_treinando = self.ator.training
        self.ator.eval()
        with torch.no_grad():
            acao = self.ator(estado_t).squeeze(0).cpu().numpy()
        self.ator.train(estava_treinando)

        if ruido is not None:
            acao = acao + ruido
        return np.clip(acao, self.acao_minima, self.acao_maxima)

    def atualizar(self, replay: ReplayBuffer) -> Dict[str, float]:
        (
            estados,
            acoes,
            recompensas,
            proximos_estados,
            terminais,
        ) = replay.amostrar(self.cfg.tamanho_lote, self.dispositivo)

        # ----- 1. Alvo de Bellman para o critico --------------------------
        # Em transicoes terminais, (1-done)=0 elimina o bootstrap. Para um
        # problema continuado, o chamador armazena done=False mesmo no corte
        # numerico usado para reiniciar a coleta.
        with torch.no_grad():
            proximas_acoes = self.ator_alvo(proximos_estados)
            q_proximo = self.critico_alvo(proximos_estados, proximas_acoes)
            alvo_q = (
                recompensas
                + self.cfg.gamma * (1.0 - terminais) * q_proximo
            )

        # ----- 2. Atualizacao do critico -----------------------------------
        self.critico.train()
        self.otimizador_critico.zero_grad(set_to_none=True)
        q_estimado = self.critico(estados, acoes)
        perda_critico = F.mse_loss(q_estimado, alvo_q)
        perda_critico.backward()
        self.otimizador_critico.step()

        # ----- 3. Atualizacao do ator --------------------------------------
        # Queremos maximizar Q(s, mu(s)). Os otimizadores minimizam, portanto
        # minimizamos -media(Q). O gradiente atravessa o critico ate a acao e,
        # em seguida, ate os parametros do ator.
        self.critico.requires_grad_(False)
        self.critico.eval()
        self.otimizador_ator.zero_grad(set_to_none=True)
        acoes_do_ator = self.ator(estados)
        perda_ator = -self.critico(estados, acoes_do_ator).mean()
        perda_ator.backward()
        self.otimizador_ator.step()
        self.critico.requires_grad_(True)
        self.critico.train()

        # ----- 4. Atualizacao suave das redes-alvo -------------------------
        self._atualizar_suavemente(self.ator_alvo, self.ator)
        self._atualizar_suavemente(self.critico_alvo, self.critico)

        return {
            "perda_critico": float(perda_critico.item()),
            "perda_ator": float(perda_ator.item()),
            "q_medio": float(q_estimado.detach().mean().item()),
            "alvo_q_medio": float(alvo_q.mean().item()),
        }

    @torch.no_grad()
    def _atualizar_suavemente(
        self, rede_alvo: nn.Module, rede_principal: nn.Module
    ) -> None:
        tau = self.cfg.tau
        for parametro_alvo, parametro in zip(
            rede_alvo.parameters(), rede_principal.parameters()
        ):
            parametro_alvo.lerp_(parametro, tau)

        # BatchNorm tambem possui buffers (media, variancia e contador).
        for buffer_alvo, buffer in zip(
            rede_alvo.buffers(), rede_principal.buffers()
        ):
            if torch.is_floating_point(buffer_alvo):
                buffer_alvo.lerp_(buffer, tau)
            else:
                buffer_alvo.copy_(buffer)

    def salvar(self, caminho: str | Path) -> None:
        torch.save(
            {
                "ator": self.ator.state_dict(),
                "critico": self.critico.state_dict(),
                "ator_alvo": self.ator_alvo.state_dict(),
                "critico_alvo": self.critico_alvo.state_dict(),
                "otimizador_ator": self.otimizador_ator.state_dict(),
                "otimizador_critico": self.otimizador_critico.state_dict(),
                "configuracao": asdict(self.cfg),
            },
            caminho,
        )
