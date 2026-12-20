"""O que o executor grava no perfil de cada execução (ADR 0008)."""

from roteiros import executor


def _variaveis(arquivo):
    linhas = arquivo.read_text(encoding="utf-8").splitlines()
    return dict(linha.split("=", 1) for linha in linhas if linha)


def test_env_do_perfil_mantem_as_chaves_e_troca_o_estado(tmp_path, monkeypatch):
    monkeypatch.setattr(executor.hermes_local, "python_da_consultora", lambda: tmp_path / "python")
    segredos = tmp_path / "origem.env"
    segredos.write_text("OPENAI_API_KEY=chave-de-teste\nESTADO_PATH=/estado/de/verdade.json\n", encoding="utf-8")
    destino = tmp_path / "perfil.env"
    estado = tmp_path / "execucao" / "estado.json"

    executor._gravar_env_do_perfil(segredos, destino, estado)

    variaveis = _variaveis(destino)
    assert variaveis["OPENAI_API_KEY"] == "chave-de-teste"
    assert variaveis["ESTADO_PATH"] == estado.as_posix()
    assert set(variaveis) == {"OPENAI_API_KEY", "ESTADO_PATH", "CONSULTORA_DIR", "CONSULTORA_PYTHON", "DESPENSA_XLSX"}


def test_env_do_perfil_sem_arquivo_de_segredos_tem_so_os_caminhos(tmp_path, monkeypatch):
    monkeypatch.setattr(executor.hermes_local, "python_da_consultora", lambda: tmp_path / "python")
    destino = tmp_path / "perfil.env"

    executor._gravar_env_do_perfil(tmp_path / "nao-existe.env", destino, tmp_path / "estado.json")

    assert set(_variaveis(destino)) == {"ESTADO_PATH", "CONSULTORA_DIR", "CONSULTORA_PYTHON", "DESPENSA_XLSX"}


def test_o_gateway_e_parado_depois_de_criar_o_perfil_e_antes_do_primeiro_turno(tmp_path, monkeypatch):
    """Um gateway que subiu só com o perfil principal recusa o perfil novo (`profile_parked`)."""
    from types import SimpleNamespace

    from roteiros.cenario import Cenario, falas_fixas

    perfil, pasta = tmp_path / "perfil", tmp_path / "pasta"
    pasta.mkdir()
    passos = []

    def preparar(*_):
        passos.append("perfil criado")
        return perfil, pasta

    def rodar(comando, **_):
        passos.append(" ".join(comando[:2]))
        resultado = '{"type": "result", "session_id": "s1", "exit_code": 0}\n'
        return SimpleNamespace(stdout=resultado, stderr="", returncode=0)

    monkeypatch.setattr(executor, "preparar_execucao", preparar)
    monkeypatch.setattr(executor.hermes_local, "ambiente_da_consultora", lambda base, hermes_home=None: {})
    monkeypatch.setattr(executor.hermes_local, "comando_hermes", lambda ambiente, argumentos: list(argumentos))
    monkeypatch.setattr(executor.subprocess, "run", rodar)
    cenario = Cenario("teste", 1, falas_fixas(("oi",)), lambda turnos, estado: ())

    executor.executar(cenario, {})

    assert passos[:3] == ["perfil criado", "gateway stop", "chat --query-file"]
