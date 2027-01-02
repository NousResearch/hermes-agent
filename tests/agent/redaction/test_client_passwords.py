"""``mysql -p<password>`` and ``sshpass -p <password>`` are masked; every other ``-p`` stays (#171212)."""

import json
import time

import pytest

from agent.outbound_files import OutboundFileError, scan_outbound_file
from agent.redact import redact_for_egress, redact_sensitive_text, redact_terminal_output

S = "Geheim" + "123Test"


def _surfaces(text):
    return (
        redact_sensitive_text(text, force=True),
        redact_sensitive_text(text, force=True, file_read=True),
        redact_terminal_output(text, "cat backup.sh", force=True),
        redact_for_egress(text),
        redact_sensitive_text(text, force=True, code_file=True),
    )


@pytest.mark.parametrize("text", [
    f"mariadb-dump -u nextcloud -p'?!99x{S}!?' nextcloud",
    f"mysql -u root -p{S} db",
    f'mysql -u root -P 3306 -p"{S}" db',
    f"/usr/bin/mysqldump -u backup -p{S} db",
    f"docker exec db mariadb -uadmin -p'{S}' db",
    f"mysqladmin -u root -p{S} status",
    f"mysqldump mydb -u root -p{S} > dump.sql",
    f"mysqlshow -uroot -p{S}",
    f"docker exec -it db mysqldump -u root -p{S} app",
    f"sudo -u root mysqladmin -h db -p{S} status",
    f"17 4 * * * root mysqldump -u root -p{S} app",
    f"ExecStart=/usr/bin/mysqldump --user=backup -p{S} app",
    f"kubectl exec db-0 -- mysql -h 127.0.0.1 -p{S}",
    f'mysql --user="backup user" -e "show tables" -p{S}',
    f"backup.sh:12:mysql -uroot -p{S} db",
    f"MYSQL_HOST=db sudo -E ./mysql -u root -p{S}",
    f"ssh host mysql -u root -p{S} -e 'call nightly()'",
    f"mysqlcheck -u root -p{S} --all-databases",
    f"mysql --socket=/run/m.sock -p{S} db",
    f"mysql -S /run/m.sock -p{S} db",
    f"sshpass -p {S} sftp host",
    f"sshpass -p {S} autossh host",
    f"sshpass -p {S} git clone host:repo",
    f"mysqlimport -u root -p{S} db table.txt",
    f"mariadb-dump -u nextcloud \\\n  -p'{S}' nextcloud",
    f"mysql -u root -p'+{S}' db",
    f"# don't lose this: mysql -u root -p'{S}' db",
    f"mysql -u root -p'{S}",  # cut inside the quotes
    f'subprocess.run(["mysql", "-uroot", "-p{S}", "db"])',
    f'os.system("mysql -u root -p{S} db")',
    f"sshpass -p '{S}' ssh -p 2222 user@host",
    f"sshpass -p{S} ssh user@host",
    f"sshpass -v -p {S} ssh user@host",
    f"sshpass -P 'Pass phrase' -p {S} ssh user@host",
    f"sshpass \\\n  -p{S} ssh user@host",
    f'["sshpass", "-p", "{S}", "ssh", "host"]',
])
def test_a_client_password_is_masked(text):
    for out in _surfaces(text):
        assert S not in out, out
        assert "-p" in out


@pytest.mark.parametrize("command", ["ssh host", "/usr/bin/scp a host:", "sudo -u me ssh host", "\\\n  rsync a host:"])
def test_a_short_word_in_front_of_a_command_is_a_password(command):
    assert "hunter" not in redact_sensitive_text(f"sshpass -p hunter {command}", force=True)


@pytest.mark.parametrize("value", ["'#%^&*!@-_=+'", '"!@#%^&*"', ",x9KqLm2"])
def test_a_password_of_symbols_or_after_a_comma_is_masked(value):
    for out in _surfaces(f"mysql -u root -p{value} db"):
        assert value.strip("'\"") not in out, out


@pytest.mark.parametrize("password", [
    'Ab9",Cd8!xy', "}k9#mQ2xLp", ")Secret123", ">Secret123", ",Secret123", "!Pass word9", "#%", 'Ab9"}', ".x9(Kq", ",hunter",
])
@pytest.mark.parametrize("command", ["mysql -u root -p'{}' db", "sshpass -p '{}' ssh host", "sudo mysql -uroot '-p{}' db"])
def test_a_password_ends_only_at_its_own_quote(command, password):
    for out in _surfaces(command.replace("{}", password)):
        assert password not in out and password[-2:] not in out, out
    text = json.dumps({"command": command.replace("{}", password), "timeout": 5})
    out = redact_sensitive_text(text, force=True)
    assert json.dumps(password)[1:-1] not in out
    assert json.loads(out)["timeout"] == 5


@pytest.mark.parametrize("password", [
    "Abc;Secret99", "Abc&Secret99", "(Secret99", ",Secret99", ")Secret99", "]Secret99", "!Secret 99", "Abc|x Secret99",
    'Abc\\"Secret99',
])
@pytest.mark.parametrize("command", [
    '["mysql", "-uroot", "-p{}", "db"]', '["mysql","-u","root","-p{}","db"]', 'mysql -uroot "-p{}" db',
    'sshpass "-p{}" ssh host', '["sshpass", "-p{}", "ssh", "host"]', '["sshpass", "-p", "{}", "ssh", "host"]',
])
def test_a_quoted_argument_is_masked_up_to_its_closing_quote(command, password):
    text = command.replace("{}", password)
    for _ in range(3):  # as it is, inside JSON, and JSON inside JSON
        for out in _surfaces(text):
            assert "Secret" not in out and "99" not in out, out
        text = json.dumps({"arguments": text})


@pytest.mark.parametrize("command", ['mysql -u root -p"{}" db', 'sshpass -p "{}" ssh host'])
def test_an_escaped_quote_belongs_to_the_password(command):
    text = command.replace("{}", 'Abc\\"Secret99')
    for depth in range(4):
        out = redact_sensitive_text(text, force=True)
        assert "Secret99" not in out and "Abc" not in out, out
        for _ in range(depth):
            out = json.loads(out)["arguments"]
        text = json.dumps({"arguments": text})


def test_the_kept_ends_of_a_long_password_do_not_cut_an_escape():
    for value in ("abcde\\fghijklmnopqrstuvwxyz", "abcdefghijklmnopqrstuvw\\xyz", 'abcde"fghijklmnopqrstuvwxyz',
                  'abcdefghijklmnopqrstuvw"xyz'):
        out = redact_sensitive_text(json.dumps({"command": f"mysql -u root -p'{value}' db"}), force=True)
        assert value[6:-4] not in json.loads(out)["command"]


@pytest.mark.parametrize("text", [
    f"mysql -h $(cat /run/dbhost) -u root -p{S} db",
    f"mysql -u $(whoami) -p{S} db",
    f"mysql --host=$(hostname) -p{S} db",
    f"mysql -h `cat /run/dbhost` -p{S} db",
    f'mysql -u root -e "SELECT 1\nFROM t" -p{S} db',
    f"mysql --user=x 2>/dev/null -p{S} db",
    f"mysql --user=x 2> /dev/null -p{S} db",
    f"mysql --user=x &>/dev/null -p{S} db",
    f"sshpass -P $(cat /tmp/p) -p {S} ssh host",
    f"sshpass -P 'two\nlines' -p {S} ssh host",
    f"echo 'two\nlines'; echo 'x\nmysql -u root -p'){S}' db",
    f"the users' tool: mysql -u root -p'){S}' db",
])
def test_a_password_after_other_quotes_a_substitution_or_a_redirect_is_masked(text):
    for out in _surfaces(text):
        assert S not in out, out


@pytest.mark.parametrize("args", [["mysql", "-u", "root", f"-p{S};x9", "db"], ["sshpass", "-p", f"{S};x9", "ssh", "host"]])
def test_an_argument_list_with_one_item_on_each_line_is_masked(args):
    listed = json.dumps(args, indent=2)
    inside = json.dumps({"content": listed})
    crlf = json.dumps({"content": listed.replace("\n", "\r\n")})
    for text in (listed, inside, json.dumps({"arguments": inside}), crlf):
        for out in _surfaces(text):
            assert S not in out and "x9" not in out, out


@pytest.mark.parametrize("text", [
    f'subprocess.run([\n    "mysql",\n    "-u", user,\n    "-p{S}",\n])',
    f'["mysql", \n "-uroot", \n "-p{S}"]',
    f'cmd = [\n    "mysqldump",\n    "-uroot",\n    f"--host={{host}}",\n    "-p{S}",\n]',
    f'subprocess.run(["mysqldump", "-h",\n                host, "-u", "root", "-p{S}", "app"])',
    f'["mysql",\r\n "-uroot",\r\n "-p{S}"]',
    f"sh \"\"\"\n  sshpass -p '{S}' \\\\\n    ssh host\n\"\"\"",
    f"sshpass -p '{S}' \\ \n  ssh host",
    f"""mysql -u root -p"'{S}'" db""",
    f"mysql -u root -p，再执行：mysql -u root -p{S} db",
])
def test_other_line_breaks_quotes_and_an_earlier_call_do_not_hide_a_password(text):
    for out in _surfaces(text):
        assert S not in out, out


@pytest.mark.parametrize("command", [
    "mysql -u root -p'Abc9\\' app", "mysql -u root '-pAbc9\\' app", "sshpass -p 'Abc9\\' ssh host", "mysql -u root -p'Abc9\\'x7",
    "mysql -u root -p'Abc9\\\\' app",
])
def test_the_commands_after_a_password_that_ends_in_a_backslash_stay_visible(command):
    rest = "; rm -rf data; echo 'done'"
    for out in _surfaces(command + rest):
        assert "Abc9" not in out and "x7" not in out and out.endswith(rest), out
    out = redact_sensitive_text(json.dumps({"command": command + rest}), force=True)
    assert "Abc9" not in out and json.loads(out)["command"].endswith(rest)


@pytest.mark.parametrize("text", [
    f"sshpass -p {S} -v ssh host",
    f"sshpass -p '{S}' -P prompt ssh host",
    f"sshpass -P prompt -v -p {S} ssh host",
    f'["sshpass", "-p", "{S}", "-v", "ssh", "host"]',
    f'["sshpass", "-P", "prompt", "-p", "{S}", "ssh", "host"]',
    f'mysql -u root -e "SELECT \\"a\\" FROM t" -p{S} db',
    f'mysql -u root -e "C:\\\\" -p"{S}" db',
    f'mysql -u root -e " show tables" -p{S} db',
    f'mysql -u root -e "SELECT {"a, " * 400}b FROM t" -p{S} db',
    f"mysql -u root -e 'SELECT '\\''a'\\'' FROM t' -p{S} db",
    f'mysql -u root -Bse "SELECT 1\nFROM t" -p{S} db',
    f'mysql -u root --execute="SELECT 1\nFROM t" -p{S} db',
    f'mysql -u root -e "\n  SELECT 1\n" -p{S} db',
    f'sshpass -P "Pass\\"phrase" -p {S} ssh host',
    f"mysql -u root -p'){S}' db # the users' db",
    f"mysql -u root -p'){S}' db # I'd check",
    f"sshpass -p '!Pass {S}' ssh host \"ls /home/users' dir\"",
    f"mysql -u root -p\"){S}\" db # see \"notes",
    f"mysql -u root -p\"){S}\" db --comment=\"don't fail\"",
    f"systemctl start mysql; mysql -u root -p{S} db",
    f"journalctl -u mysql\nmysql -u root -p{S} db",
    f"After systemctl restart, run mysql -u root -p{S} db",
    f"After systemctl run mysql -u root -p{S} db",
    f"Look at journalctl -xe, then mysql -u root -p{S} db",
    f'["systemctl restart mysql", "mysql -u root -p{S} db"]',
    f'["systemctl show mysql", "mysql -u root -p{S} db"]',
    f"if x; then\n    journalctl -u mysql -n 50\n    mysql -u root -p{S} db\nfi",
    f"mysqlimport --lines-terminated-by='\\n' -u root -p{S} db x.csv",
    f'mysqldump -u root --lines-terminated-by="\\r\\n" -p{S} db',
    f'mysql --ssl-ca="C:\\certs\\new\\ca.pem" -u root -p{S} db',
    f'mysqldump -u root --where="id > 5\n AND x = 1" -p{S} db t',
])
def test_other_options_and_stray_quotes_do_not_hide_a_password(text):
    for _ in range(3):  # as it is, inside JSON, and JSON inside JSON
        for out in _surfaces(text):
            assert S not in out, out
        text = json.dumps({"arguments": text})


@pytest.mark.parametrize("text", [
    "journalctl --unit mysql -S today -perr",
    "systemctl show mysql -P ExecStart -pMainPID",
    "sudo systemctl --no-pager show mysql -P ExecStart -pMainPID",
    '    mysql -u root -p".$pw." db";',  # one line of a longer string
    "cmd = rb'mysql -u root -p'+pw+b' db'",
    "cmd = b'mysql -u root -p'+pw+b' db'",
    'cmd = b"mysql -u root -p"+pw+b" db"',
    "x = br'sshpass -p '+pw+b' ssh h'",
    'c = "mysql -h";\nc2 = " grep -phunter2"',
    'c = "mysql -h ";\nc2 = " grep -phunter2"',
    'a = "mysql -h"+x\nb = " ssh -p2222x host"',
    'run("mysql -h " + host)\nrun(" grep -pfoo")',
    "mysql -u root -pYOUR_ROOT_PASSWORD",
    "mysql -u root -pyour_db_password",
    "mysql -u root -p'your-secure-password'",
    "mysql -u root -pDB_PASSWORD",
    "mysql -u root -pMYSQL_ROOT_PASSWORD",
    "sshpass -p 'your-ssh-password' ssh host",
    "Run mysql -u root -pPASSWORD.",
    "Did you run mysql -u root -p[password]?",
    "mysql -u root -p[password]，然后选择数据库。",
])
def test_units_source_code_and_examples_stay(text, tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(text, encoding="utf-8")
    assert scan_outbound_file(readme).files
    for _ in range(3):
        for out in _surfaces(text):
            assert out == text
        text = json.dumps({"arguments": text})


@pytest.mark.parametrize("value", ["your_s3cr3t_password", "Secret1_PASSWORD", "changeme", "'password!'"])
def test_a_password_that_resembles_an_example_is_masked(value):
    assert value.strip("'") not in redact_sensitive_text(f"mysql -u root -p{value} db", force=True)


def test_an_unfinished_quote_ends_with_its_line_or_string():
    out = redact_sensitive_text(f"mysql -u root -p'{S}\necho 'done'", force=True)
    assert S not in out and out.endswith("\necho 'done'")
    out = redact_sensitive_text(json.dumps({"command": f"mysql -u root -p'{S}", "note": "x' y"}), force=True)
    assert S not in out and json.loads(out)["note"] == "x' y"


def test_a_readme_with_an_example_password_can_be_uploaded(tmp_path):
    readme = tmp_path / "README.md"
    examples = "mysql -u root -pPASSWORD\nmysql -u root -pyourpassword db\nmysql -u root -pXXXX\nsshpass -p password ssh host\n"
    readme.write_text(examples, encoding="utf-8")
    assert scan_outbound_file(readme).files
    readme.write_text(f"{examples}mysql -u root -p{S} db\n", encoding="utf-8")
    with pytest.raises(OutboundFileError) as refused:
        scan_outbound_file(readme)
    assert refused.value.code == "FILE_SECRET_DETECTED"


def test_an_all_digit_sshpass_password_is_masked():
    assert "84629" not in redact_sensitive_text("sshpass -p 84629 ssh -p 2222 host", force=True)
    assert "-p 2222" in redact_sensitive_text("sshpass -p 84629 ssh -p 2222 host", force=True)


@pytest.mark.parametrize("text", [
    "ssh -p 2222 user@host",
    "sshpass -e ssh -p 2222 user@host",
    "docker run -p 8080:80 nginx",
    "docker run -d --name mysql -p3306:3306 -p127.0.0.1:33060:33060 mysql:8",
    "docker run --name mysql -p[::1]:3306:3306 mysql:8",
    "docker run --name mysql -pweb:80 mysql:8",
    "docker run mysql -p[::1]:3306:3306",
    "kubectl logs mysql -p=true",
    'docker run --name "mysql" -pweb:80 mysql:8',
    "sudo -u mysql cp -pr /var/lib/mysql /backup/mysql",
    "sudo -u mysql tar -pxzf backup.tgz",
    "Stop mysql first, then run cp -pr /var/lib/mysql /backup",
    "mvn clean install -P mysql -pl core -am",
    "journalctl -u mysql -perr -b",
    "journalctl -u mysql -S today -perr",
    "docker exec db mysqldump -pr",
    '<button data-copy="mysql -u root -p">Copy</button><i class="x">',
    "systemctl show mysql -pMainPID",
    'docker exec db sh -c "mysqldump -u root -p\\$MYSQL_ROOT_PASSWORD app"',
    'ssh host "mysql -u root -p\\$(cat /root/pw) app"',
    'run "mysqldump -u #{user} -p#{password} #{db}"',
    'system("sshpass -p #{password} ssh host")',
    "登录：mysql -u root -p，然后输入密码",
    "登录：mysql -u root -p,然后输入密码",
    "mysql -u root -pを実行してパスワードを入力します",
    "Run “mysql -u root -p” and enter the password.",
    "nmap -Pn --script mysql -h -p3306,33060 10.0.0.5",
    "find / -name mysqldump -print",
    "find / -type f -name mysqldump -perm -111",
    "find / -name mysql -user root -print0 | xargs -0 ls -l",
    'find . -name "mysql" -prune -o -print',
    "find /usr/bin/mysql -printf '%s'",
    "cp /usr/bin/mysqldump -pr /backup/",
    "docker exec db ls mysql -pr",
    "find / -name sshpass -print",
    'Did you run "mysql -u root -p"?',
    "Have you tried 'mysql -u root -p'? It's what I'd do.",
    "\"mysql -u root -p'\" + pw + \"' db\"",
    "\"sshpass -p '\" + self.password + \"' ssh host\"",
    '["sshpass", "-p", self.password, "ssh", host]',
    '["sshpass", "-p", password] + ssh_cmd',
    'exec.Command("sshpass", "-p", cfg.Password, "ssh")',
    '{"pattern": "sshpass -p", "path": "/srv"}',
    '["sshpass -p", "sshpass -e", "expect"]',
    "nmap --script mysql -p3306,33060 10.0.0.5",
    "Don't run 'mysql -u root -p' on the server.",
    "If it doesn't connect, run 'mysql -u root -p'\nand enter the password.",
    'c="mysql -p"+pw+" db"',
    'x={cmd:"mysql -p",n:1,s:"a"}',
    "tar -C /var/lib/mysql -pxzf backup.tgz",
    "mkdir -p /tmp/mysql",
    'mysql -u root -p"$MYSQL_PASSWORD" db',
    "mysql -u root -p$(cat pw) db",
    "mysql -u root -p mydb",
    "mysql -u root \\\n  -p mydb",
    "mysql -u root db\ngrep -phunter2 notes.txt",
    "mysql -u root db | grep -phunter2",
    "Run `mysql -u root -p`, then `sshpass -p`.",
    "Try mysql -u root -p, or sshpass -p.",
    "mysql -u root -p*** db",
    "Use sshpass -p to specify the password.",
    "Use sshpass -p to ssh into the host without a prompt.",
    "Use sshpass -p with ssh or scp.",
    "The sshpass -p parameter exposes the password.",
    "sshpass -p passwords are visible in ps output.",
    "sshpass -p — password on the command line",
    "SYNOPSIS: sshpass -p PASSWORD, or -e",
    "mysql -p[password], --password[=password]",
    "usage: mysql [-h host] -p[password]",
    "mysql -h host -u user -p[password] [database]",
    "Run mysql -u root -p,then enter the password.",
    'cmd = "mysql -u root -p".split(" ")',
    'cmd = "mysql -u root -p".replace("root", user)',
    'same = "mysql -u root -p"=="mysql -u root"',
    'subprocess.run("mysql -u root -p", shell=True)',
    'cmd = "mysql -u root -p" + password + " db"',
    "cmd = 'sshpass -p ' + password + ' ssh host'",
    'cmd = f"mysql -u root -p{password} db"',
    '["mysql", "-u", "root", "-p", "db"]',
    'cmd = "sudo mysql -u root -p" + password + " db"',
    'cmd = "docker exec db mysql -u root -p" + password + " db"',
    "cmd = f'mysql -u root -p'+pw+' db'",
    "$c = 'mysql -u root -p' . $pw . ' db';",
    'ssh host "cd /srv\nmysql -u root -p", user, "x"',
    """ssh host "cd /srv\nmysql -u root -p'"$pw"' db\"""",
    """$c = "cd /srv\nmysql -u root -p'" . $pw . "' db";""",
    '["mysql", "-uroot", "-p" + password, "db"]',
    """["mysql", "-uroot", "-p'%s'" % pw, "db"]""",
    "mysql -u root -p'\", \"note\": \"it's\"}",
    "find / -name mysql -uid 0 -print",
    "find /var -name mysqldump -used 1 -path '*bin*'",
    "grep -r mysql -h -pattern",
    "ls -la mysql -h -print",
    'mysql -u root "-p mydb"',
    "Run 'cd /srv;\nmysql -u root -p' on the users' server.",
])
def test_other_uses_of_the_flag_stay(text):
    for out in _surfaces(text):
        assert out == text


@pytest.mark.parametrize("command", [
    f"mysql -u root -p{S}",
    f'mysql -u root -p"{S}" db',
    f"cd /srv\nmysql -u root -p'{S}'",
    'bash -c "mysql -u root -p"',
    f'bash -c "mysql -u root -p{S}"',
    f'sshpass -p "{S}" ssh host',
    f"mysql -u root -p'{S}",  # cut inside the quotes
    f'mysql -u root -p"{S}',
])
def test_a_command_inside_json_stays_json(command):
    text = json.dumps({"command": command, "timeout": 5})
    out = redact_sensitive_text(text, force=True)
    assert S not in out
    assert json.loads(out)["timeout"] == 5


@pytest.mark.parametrize("command", [
    "systemctl stop mysql\ncp -pr /var/lib/mysql /backup",
    "mysql -u root db\ngrep -phunter2 notes.txt",
    "alias m='mysql -u root -p'\nalias l='ls -la'",
    'echo "mysql -u root -p"\nrm -rf build\necho "done"',
    "CMD = 'sshpass -p'\nOTHER = 'x'",
    "I don't have access. Run 'mysql -u root -p' and enter the password.",
    "mysql -u root -pを実行してパスワードを入力します",
    "登录：mysql -u root -p,然后输入密码",
    "“mysql -u root -p” 然后",
])
def test_other_text_inside_json_stays(command):
    text = json.dumps({"command": command, "note": "it's fine"})
    assert redact_sensitive_text(text, force=True) == text


@pytest.mark.parametrize("command", [
    f'bash -c "mysql -u root -p{S}"',
    f"mysql -u root -p{S}\nls -la",
    f'mysql --user="backup user" -p{S} db',
    f"mysqldump -u root \\\n  -p{S} app",
    f"sshpass -p '{S}' ssh host\n",
    f"sshpass -p '{S}' \\\n  ssh host",
])
def test_json_inside_json_stays_json(command):
    text = json.dumps({"arguments": json.dumps({"command": command})})
    out = redact_sensitive_text(text, force=True)
    assert S not in out
    inner = json.loads(json.loads(out)["arguments"])["command"]
    assert inner.count("\n") == command.count("\n")


def test_prose_inside_json_inside_json_stays():
    for prose in ("mysql -u root -pを実行", 'Did you run "mysql -u root -p"?\n"yes"', 'run "mysql -u root -p"\nand wait'):
        text = json.dumps({"arguments": json.dumps({"note": prose})})
        assert redact_sensitive_text(text, force=True) == text


def test_a_line_full_of_client_names_is_scanned_in_linear_time():
    start = time.perf_counter()
    for unit in ("mysql ", "mysql -u a ", '"mysql -p", ', "'sshpass -p ' ", "sshpass -v ", "mysql -p'a ", "mysql -p'a\\n", "\\n",
                 "mysql -u a -p',a ", 'mysql -u a "-pa ', "mysql -h $(a ", "mysql -u a <", "mysql,-u,a,-p$,", "'sshpass -p ', ",
                 'mysql -u a -e "\\\\"', "mysql -e '\\''", "sshpass -p a -v ", "mysql -u a -p'b\\' ", "systemctl show mysql -u a -pb "):
        redact_sensitive_text("mysql -p'" + unit * 10_000 + "-p x", force=True)
    redact_sensitive_text(f"sshpass -p{S} " + "\\" * 100_000, force=True)
    redact_sensitive_text("mysql -u root -p" + "\\" * 100_000 + "n", force=True)
    assert time.perf_counter() - start < 10
