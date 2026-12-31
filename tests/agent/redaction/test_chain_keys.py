"""API keys in blockchain RPC URLs and wallet keys under ``*_PK`` names."""

import json

import pytest

from agent.outbound_files import scan_outbound_directory
from agent.redact import redact_sensitive_text, redact_terminal_output
from agent.tool_dispatch_helpers import make_tool_result_message

HEX = "3f9c2a7b1e4d8f0a6c5b9e2d7a1f4c8b"
MIXED = "aB3-xY9_kLmN0pQrStUvWxYz12345678"
UUID = "1fdca607-b33b-43e8-b763-a545b7fcccc5"
CID = "QmYwAPJzv5CZsnA625s3Xf2nemtYgPpHdWEz79ojWWnTxP"


def redacted(text):
    return (redact_sensitive_text(text, force=True), redact_sensitive_text(text, force=True, file_read=True),
            redact_terminal_output(text, "python app.py", force=True))


@pytest.mark.parametrize("key", [HEX, HEX + "9e2d7a1f", MIXED, UUID])
@pytest.mark.parametrize("url", [
    "https://bsc.blockpi.network/v1/rpc/{}",
    "https://eth-mainnet.g.alchemy.com/v2/{}",
    "wss://mainnet.infura.io/ws/v3/{}",
    "https://x.quiknode.pro/{}/",
    "https://rpc.ankr.com/eth/{}",
    "https://1rpc.io/{}/eth",
    "https://lb.drpc.org/ogrpc?network=ethereum&dkey={}",
    "HTTPS://Eth-Mainnet.Alchemy.com:443/v2/{}",
])
@pytest.mark.parametrize("around", ["{}", "BSC_RPC_URL={}", "see {}.", "({})", "[{}](x), y", '{{"url": "{}"}}',
                                    '"{{\\"url\\": \\"{}\\"}}"', "│ RPC │{}│"])
def test_the_key_of_an_rpc_url_is_masked(url, key, around):
    text = around.format(url.format(key))
    for out in redacted(text):
        assert key not in out
        assert url.split("{")[0] in out
        head, tail = text.split(key)
        assert out.startswith(head) and out.endswith(tail)


@pytest.mark.parametrize("key", [
    "AbCdEfGhIjKlMnOpQr123", "3xK9mP2qR7vW1zA4cE6gH8", "V1StGXR8_Z5jdHi6B-myT", "qWeRtYuIoP-aSdFgHjK12",
    "a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6",
    "A1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6", UUID.upper(),
])
def test_other_forms_of_a_path_key_are_masked(key):
    for out in redacted(f"https://mainnet.gateway.tenderly.co/{key}, https://1rpc.io/{key}/ipfs/{CID}"):
        assert key not in out
        assert out.endswith(f"/ipfs/{CID}")


@pytest.mark.parametrize("url", [
    "https://lb.drpc.org/ogrpc?network=ethereum&amp;dkey={}",
    "https://lb.drpc.org/ogrpc?network=ethereum&#38;dkey={}",
    "https://lb.drpc.org/ogrpc?network=ethereum&#038;dkey={}",
    "https://lb.drpc.org/ogrpc?network=ethereum&#x26;dkey={}",
    "https://lb.drpc.org/ogrpc?network=ethereum\\u0026dkey={}",
    "https://lb.drpc.org/ogrpc?network=ethereum\\\\u0026dkey={}",
    "https://lb.drpc.org/ogrpc?chains=eth,bsc&dkey={}",
    "https://lb.drpc.org/ogrpc?chains=(eth;bsc*)&dkey={}",
    "https://lb.drpc.org/ogrpc;v=1?network=ethereum&dkey={}",
    "https://rpc.ankr.com/multichain/eth,bsc/{}",
])
def test_a_separator_before_the_key_does_not_hide_it(url):
    link = f",https://github.com/o/r/commit/{HEX}9e2d7a1f?key={HEX}"
    for out in redacted(url.format(MIXED) + link):
        assert MIXED not in out
        assert out.startswith(url.split("{")[0]) and out.endswith(link)


@pytest.mark.parametrize("text", [
    f"https://github.com/o/r/commit/{HEX}9e2d7a1f",
    f"https://alchemy.com.example.org/v2/{HEX}",
    f"https://alchemy.community/v2/{HEX}",
    "https://www.alchemy.com/docs/reference/eth-getlogs-and-eth-getblockbynumber-2",
    f"https://docs.infura.io/{MIXED}",
    "https://alchemy.com/blog/how-to-build-a-web3-app-in-2026-with-erc-4337",
    "https://dashboard.tenderly.co/tx/mainnet/0x" + HEX * 2,
    "https://eth-mainnet.g.alchemy.com/v2/${ALCHEMY_KEY}",
    "https://eth-mainnet.g.alchemy.com/v2/YOUR_API_KEY",
    f"https://ipfs.infura.io/ipfs/{CID}",
    f"https://ipfs.infura.io/ipfs/{CID}/AnnualFinancialReport2025.pdf",
    f"https://ipfs.infura.io/ipns/{CID}/reports/AnnualReport2025.pdf",
    "https://alchemy.com/overviews/Getting-Started-2026",
    "https://alchemy.com/overviews/Web3-SDKs-for-2026",
    "https://alchemy.com/overviews/How-to-Build-a-dApp-in-2026",
    "https://lb.drpc.org/ogrpc?network=eth,//example.org/items?key=publiccatalogitem2026",
    f"https://lb.drpc.org/ogrpc?network=ethereum#&dkey={HEX}",
    f"https://rpc.ankr.com/eth,{HEX}9e2d7a1f",
    "https://rpc.ankr.com/eth",
    f"https://rpc.ankr.com/eth,https://github.com/o/r/commit/{HEX}9e2d7a1f",
    f"[https://rpc.ankr.com/eth](https://github.com/o/r/commit/{HEX}9e2d7a1f)",
])
def test_other_urls_stay(text):
    assert redact_sensitive_text(text, force=True) == text


@pytest.mark.parametrize("line", ["DEPLOYER_PK={}", "export PK={}", "PK: '{}'", '"BOT_PK": "{}"',
                                  r'{{"output": "{{\"BOT_PK\": \"{}\"}}"}}', r'\\\"BOT_PK\\\": \\\"{}\\\"',
                                  r"A=1\nPK={}", "{{'PK': '{}', 'name': 'x'}}", "SK=1\nPK={}",
                                  '{{"DEPLOYER_PK": "{}", "SK": "x"}}', '{{"db": {{"SK": "x"}}, "PK": "{}"}}',
                                  '{{"PK": "{}", "db": {{"SK": "x"}}}}'])
def test_a_wallet_key_is_masked(line):
    key = "0x" + HEX + HEX.upper()
    for out in redacted(line.format(key)):
        assert key not in out


@pytest.mark.parametrize("result", [
    {"BOT_PK": "0x" + HEX * 2, "chain": 1},
    {"output": json.dumps({"BOT_PK": "0x" + HEX * 2})},
    [{"env": {"PK": "0x" + HEX * 2}}],
])
@pytest.mark.parametrize("indent", [None, 2])
def test_a_wallet_key_in_the_json_of_a_tool_result_is_masked(result, indent, monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    content = make_tool_result_message("mcp__wallet__config", json.dumps(result, indent=indent), "c1")["content"]
    assert "PK" in content and HEX not in content


def test_a_tool_result_stays_when_redaction_is_off(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    result = json.dumps({"BOT_PK": "0x" + HEX * 2})
    assert result in make_tool_result_message("mcp__wallet__config", result, "c1")["content"]


@pytest.mark.parametrize("record", [
    '{{"PK": "{}", "SK": "receipt"}}', '{{"SK": "receipt#1", "n": 1, "PK": "{}"}}', '{{\n  "PK": "{}",\n  "n": 1,\n  "SK": 7\n}}',
])
def test_the_key_of_a_database_record_stays(record, tmp_path):
    text = record.format("0x" + HEX * 2)
    for out in redacted(text):
        assert out == text
    (tmp_path / "item.json").write_text(text)
    scan_outbound_directory(tmp_path)  # raises when the file would be refused
    assert HEX not in redact_sensitive_text(text, force=True, secret_file=True)


def test_a_record_with_a_second_key_is_masked():
    assert HEX not in redact_sensitive_text(json.dumps({"PK": "0x" + HEX * 2, "SK": "0x" + HEX * 2}), force=True).split("SK")[0]


@pytest.mark.parametrize("text", ["https://mainnet.infura.io/v3/{}", "https://lb.drpc.org/ogrpc?dkey={}", "BOT_PK=0x{0}{0}"])
def test_a_file_read_gets_the_mask_that_cannot_be_written_back(text):
    out = redact_sensitive_text(text.format(HEX), force=True, file_read=True)
    assert out == text.split("{")[0].removesuffix("0x") + "«redacted-secret»"


@pytest.mark.parametrize("line", ["USER_PK=12", "TX_HASH=0x" + HEX * 2, "PKG=0x" + HEX * 2, "APK=0x" + HEX * 2, "PK=0x" + HEX])
def test_other_values_stay(line):
    assert redact_sensitive_text(line, force=True, code_file=True) == line
