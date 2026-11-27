# Função de perda do OCP-PINN de difusão magnética

A rede prevê o potencial normalizado \(z(x,t)=a(x,t)/a_s\), o adjunto \(P(x,t)\) e o controle \(u(x,t)\). Aqui \(a_s\) é a escala do potencial, \(L\) é o comprimento do domínio e \(T\) é o horizonte de tempo. As derivadas abaixo são em relação às coordenadas físicas \(x,t\). Definimos \(e=z-z_{\mathrm{ref}}\).

Cada termo é a média dos quadrados do resíduo normalizado. Para \(N\) pontos de avaliação,

$$
\operatorname{MSE}(R)=\frac{1}{N}\sum_{i=1}^{N}R_i^2.
$$

Na [configuração Fourier](results_fourier/training_config.json), a loss total é

$$
\mathcal L =
\mathcal L_{\mathrm{state}} + 5\mathcal L_{\mathrm{adjoint}}
+ 2\mathcal L_{\mathrm{optimality}} + 10\mathcal L_{\mathrm{initial}}
+ 10\mathcal L_{\mathrm{terminal}} + \mathcal L_{\mathrm{data}}.
$$

## 1. Equação de estado

$$
\mathcal L_{\mathrm{state}} =
\operatorname{MSE}\!\left(
\frac{T}{s_{\mathrm{state}}}
\left[z_t-Dz_{xx}-g(u+f)\right]\right).
$$

\(D\) é a difusividade, \(g\) é o ganho de entrada e \(f(x,t)\) é o forçamento conhecido. O resíduo é avaliado nos pontos de colocação espaço-temporais.

## 2. Equação do adjunto

$$
\mathcal L_{\mathrm{adjoint}} =
\operatorname{MSE}\!\left(
\frac{-TP_t-DTP_{xx}+\delta P-2q_a e+2\kappa L^2 e_{xx}}
{s_{\mathrm{adjoint}}}\right).
$$

\(q_a\) é o peso de rastreamento do potencial, \(\kappa\) incorpora o peso de rastreamento do campo e \(\delta\) vem do desconto temporal. O termo é avaliado nos mesmos pontos de colocação.

## 3. Condição de otimalidade do controle

$$
\mathcal L_{\mathrm{optimality}} =
\operatorname{MSE}\!\left(
\frac{u-\Pi_{\mathcal U}(-\beta P/(2r))}{s_u}\right),
\qquad \beta=gT.
$$

\(r\) é o peso do controle no custo. A projeção \(\Pi_{\mathcal U}\) satura o argumento em \([-u_{\max},u_{\max}]\) quando há limite de atuação e é a identidade quando o controle é ilimitado.

## 4. Condição inicial

$$
\mathcal L_{\mathrm{initial}} =
\operatorname{MSE}\!\left(\frac{z(x,0)-z_0(x)}{s_z}\right).
$$

\(z_0(x)\) é o perfil inicial do potencial normalizado. O campo físico correspondente é \(B_y(x,0)=-a_s\,\partial_x z(x,0)\).

## 5. Condição terminal do adjunto

$$
\mathcal L_{\mathrm{terminal}} =
\operatorname{MSE}\!\left(
\frac{P(x,T)-2(w_T/T)\left[q_a e(x,T)-\kappa L^2e_{xx}(x,T)\right]}
{s_P}\right) \qquad (w_T\ne 0).
$$

\(w_T\) é o peso do custo terminal do problema de controle. Na [execução Fourier](results_fourier/config.json), \(w_T=0\), a arquitetura impõe \(P(x,T)=0\) e o código atribui zero a esse termo. O peso **10** na loss é o multiplicador do resíduo quando o termo está ativo.

## 6. Dados opcionais de estado

$$
\mathcal L_{\mathrm{data}} =
\frac{1}{N_d}\sum_{j=1}^{N_d}
\left(\frac{z(x_j,t_j)-z_j^{\mathrm{obs}}}{s_z}\right)^2
\qquad (N_d>0).
$$

As observações \(z_j^{\mathrm{obs}}\) são medições do potencial normalizado. Sem medições, \(\mathcal L_{\mathrm{data}}=0\), como registrado no [histórico Fourier](results_fourier/training_history.csv).

## Coeficientes e escalas

Com permeabilidade \(\mu_0\mu_r\), condutividade \(\sigma\), escala de densidade de corrente \(j_s\), escala de campo \(B_s\), passo de tempo \(\Delta t\), fator de desconto \(\gamma\) e peso de campo \(q_B\), o código usa

$$
D=\frac{1}{\mu_0\mu_r\sigma},\qquad
g=\frac{j_s}{\sigma a_s},\qquad
\delta=-\frac{T}{\Delta t}\log\gamma,\qquad
\kappa=q_B\left(\frac{a_s}{B_s L}\right)^2.
$$

Se \(\alpha=DT/L^2\), \(q_{\mathrm{eff}}=q_a+\kappa\pi^2\) e \(A_m\) são as amplitudes dos modos da referência normalizada, as escalas são

$$
\begin{aligned}
s_z &= \max\!\left(1,\max_i |z_0(x_i)|,\sum_m |A_m|\right),\\
s_P &= \max\!\left(
\frac{2q_{\mathrm{eff}}s_z}{\alpha\pi^2+\delta+1},
2\frac{w_T}{T}q_{\mathrm{eff}}s_z,10^{-8}\right),\\
s_{\mathrm{state}} &= s_z\max(1,\alpha\pi^2),\\
s_{\mathrm{adjoint}} &= \max(1,2q_{\mathrm{eff}}s_z).
\end{aligned}
$$

O máximo em \(s_z\) usa os valores iniciais nos nós internos. A escala do controle \(s_u\) é \(u_{\max}\) quando há limite de atuação e \(1\) caso contrário. A arquitetura também impõe \(z=P=0\) nas duas extremidades espaciais.

[Implementação dos resíduos e da loss](magnetic_diffusion_ocp_pinn.py#L398)
