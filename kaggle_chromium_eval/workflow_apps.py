"""Deterministic local HTTP server serving 4 day-to-day & professional web apps for Chromium evaluation."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CSS = """*{box-sizing:border-box;font-family:system-ui,sans-serif}body{margin:0;width:1280px;height:720px;background:#f4f6f9;color:#111827}
header{background:#111827;color:#fff;padding:12px 20px;display:flex;justify-content:space-between;align-items:center}
main{padding:16px 20px}button,input,select,textarea{padding:7px 10px;border:1px solid #9ca3af;border-radius:6px;font-size:14px}
button{background:#2563eb;color:#fff;border:none;cursor:pointer}.sec{background:#e5e7eb;color:#111827}
.modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.5);align-items:center;justify-content:center}
.box{background:#fff;padding:18px;border-radius:8px;width:360px;display:flex;flex-direction:column;gap:8px}
.row{display:flex;gap:10px;align-items:center;background:#fff;padding:10px;border:1px solid #d1d5db;margin-bottom:6px;border-radius:6px}
table{width:100%;border-collapse:collapse;background:#fff}th,td{border:1px solid #cbd5e1;padding:8px;text-align:left}
th{background:#1e293b;color:#fff;cursor:pointer}.cols{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.col{background:#e2e8f0;padding:10px;border-radius:8px;min-height:420px}.side{display:flex;gap:16px}
nav{width:200px;display:flex;flex-direction:column;gap:6px}.panel{flex:1;background:#fff;padding:16px;border-radius:8px;border:1px solid #d1d5db}"""

MAIL = f"""<!doctype html><html><head><title>MailDesk</title><style>{CSS}</style></head><body><header><b>MailDesk</b><button id=m-compose onclick="document.getElementById('m-modal').style.display='flex'">Compose</button></header>
<main><div class=row><input id=m-search placeholder="Search mail" oninput="f()"><button id=m-unread class=sec onclick="u=!u;this.dataset.on=u;f()">Filter Unread</button><span id=m-status>Inbox: 2</span></div>
<div id=m-list><div class=row data-u=1 id=mail-1><button class="sec m-star" onclick="this.dataset.s='1';this.textContent='★'">☆</button><b>Q4 Report</b><button class="sec m-arch" onclick="this.parentElement.remove();document.getElementById('m-status').textContent='Archived: 1'">Archive</button></div>
<div class=row data-u=0 id=mail-2><button class="sec m-star" onclick="this.dataset.s='1';this.textContent='★'">☆</button><span>Welcome</span></div></div>
<div id=m-sent></div></main><div id=m-modal class=modal><div class=box><b>Compose Email</b><input id=m-to placeholder=To><input id=m-subj placeholder=Subject><textarea id=m-body placeholder=Body></textarea>
<button id=m-send onclick="document.getElementById('m-sent').textContent='Sent:'+document.getElementById('m-to').value;document.getElementById('m-modal').style.display='none'">Send</button></div></div>
<script>let u=false;function f(){{let q=document.getElementById('m-search').value.toLowerCase();document.querySelectorAll('#m-list .row').forEach(r=>r.style.display=(r.textContent.toLowerCase().includes(q)&&(!u||r.dataset.u==='1'))?'flex':'none')}}</script></body></html>"""

SHEET = f"""<!doctype html><html><head><title>SheetGrid</title><style>{CSS}</style></head><body><header><b>SheetGrid</b><div><button id=s-add onclick="let r=document.getElementById('s-tb').insertRow();['New',0,0,0,0].forEach((v,i)=>r.insertCell(i).innerHTML=i?'<input type=number value='+v+'>':v)">Add Row</button> <button id=s-exp class=sec onclick="document.getElementById('s-msg').textContent='CSV Exported'">Export CSV</button></div></header>
<main><div id=s-msg>Ready</div><table id=s-tbl><thead><tr><th data-col=0>Item</th><th data-col=1 onclick="let b=document.getElementById('s-tb');[...b.rows].sort((x,y)=>(+x.cells[1].firstChild.value)-(+y.cells[1].firstChild.value)).forEach(r=>b.appendChild(r));this.dataset.sorted='1'">Q1 ↕</th><th>Q2</th><th>Q3</th><th>Q4</th></tr></thead>
<tbody id=s-tb>{''.join(f"<tr><td>Dept{i}</td><td><input type=number value='{100*(7-i)}'></td><td><input type=number value='{50*i}'></td><td><input type=number value='{60*i}'></td><td><input type=number value='{70*i}'></td></tr>" for i in range(1,7))}</tbody></table></main></body></html>"""

TASK = f"""<!doctype html><html><head><title>TaskBoard</title><style>{CSS}</style></head><body><header><b>TaskBoard</b><button id=t-new onclick="document.getElementById('t-modal').style.display='flex'">+ New Ticket</button></header>
<main class=cols><div class=col id=t-backlog><b>Backlog</b><div class=row id=card-1>Audit CSS</div></div>
<div class=col id=t-prog><b>In Progress</b><div class=row id=card-2><span>Ship Auth</span><button class=t-done-btn onclick="document.getElementById('t-done').appendChild(document.getElementById('card-2'))">Move to Done</button></div></div>
<div class=col id=t-done><b>Done</b></div></main>
<div id=t-modal class=modal><div class=box><b>New Ticket</b><input id=t-title placeholder=Title><select id=t-prio><option>Low</option><option>Med</option><option>High</option></select>
<button id=t-create onclick="let d=document.createElement('div');d.className='row';d.textContent=document.getElementById('t-title').value+' ['+document.getElementById('t-prio').value+']';document.getElementById('t-backlog').appendChild(d);document.getElementById('t-modal').style.display='none'">Create</button></div></div></body></html>"""

HUB_TABS = "".join(
    f'<button class=sec id=tab-{t} onclick="document.getElementById(\'h-tab\').textContent=\'{t.title()}\'">{t.title()}</button>'
    for t in ("profile", "security", "billing", "notifications")
)
HUB = f"""<!doctype html><html><head><title>SettingsHub</title><style>{CSS}</style></head><body><header><b>SettingsHub</b><span id=h-status>Clean</span></header>
<main class=side><nav>{HUB_TABS}</nav>
<div class=panel><b id=h-tab>Profile</b><div class=row><label><input type=checkbox id=sw-2fa> Enable 2FA</label></div><button id=h-save onclick="document.getElementById('h-modal').style.display='flex'">Save</button></div></main>
<div id=h-modal class=modal><div class=box><b>Confirm Changes</b><button id=h-confirm onclick="document.getElementById('h-status').textContent='Saved';document.getElementById('h-modal').style.display='none'">Confirm Changes</button></div></div></body></html>"""

ORACLE = {
    "maildesk": [
        ("Click the Compose button", "click", None, "#m-compose", "getComputedStyle(document.querySelector('#m-modal')).display==='flex'"),
        ("Click the To input field", "type", "boss@co.dev", "#m-to", "document.querySelector('#m-to').value==='boss@co.dev'"),
        ("Click the Subject input field", "type", "Q4 Status", "#m-subj", "document.querySelector('#m-subj').value==='Q4 Status'"),
        ("Click the Send button", "click", None, "#m-send", "document.querySelector('#m-sent').textContent.includes('boss@co.dev')"),
        ("Click the star button next to Q4 Report", "click", None, "#mail-1 .m-star", "document.querySelector('#mail-1 .m-star').dataset.s==='1'"),
        ("Click the Filter Unread button", "click", None, "#m-unread", "document.querySelector('#m-unread').dataset.on==='true'"),
    ],
    "sheetgrid": [
        ("Click the Add Row button", "click", None, "#s-add", "document.querySelectorAll('#s-tb tr').length===7"),
        ("Click the Q1 budget cell for Dept1", "type", "999", "#s-tbl tbody tr:nth-child(1) td:nth-child(2) input", "document.querySelector('#s-tbl tbody tr:nth-child(1) td:nth-child(2) input').value==='999'"),
        ("Click the Q1 column sort header", "click", None, "th[data-col='1']", "document.querySelector('th[data-col=\"1\"]').dataset.sorted==='1'"),
        ("Click the Export CSV button", "click", None, "#s-exp", "document.querySelector('#s-msg').textContent==='CSV Exported'"),
    ],
    "taskboard": [
        ("Click the + New Ticket button", "click", None, "#t-new", "getComputedStyle(document.querySelector('#t-modal')).display==='flex'"),
        ("Click the Title input field", "type", "Fix auth", "#t-title", "document.querySelector('#t-title').value==='Fix auth'"),
        ("Click the Create button", "click", None, "#t-create", "document.querySelector('#t-backlog').textContent.includes('Fix auth')"),
        ("Click the Move to Done button on Ship Auth", "click", None, "#card-2 .t-done-btn", "document.querySelector('#t-done #card-2')!==null"),
    ],
    "settingshub": [
        ("Click the Security tab", "click", None, "#tab-security", "document.querySelector('#h-tab').textContent==='Security'"),
        ("Click the Enable 2FA checkbox", "click", None, "#sw-2fa", "document.querySelector('#sw-2fa').checked===true"),
        ("Click the Save button", "click", None, "#h-save", "getComputedStyle(document.querySelector('#h-modal')).display==='flex'"),
        ("Click the Confirm Changes button", "click", None, "#h-confirm", "document.querySelector('#h-status').textContent==='Saved'"),
    ],
}
ROUTES = {"/maildesk": MAIL, "/sheetgrid": SHEET, "/taskboard": TASK, "/settingshub": HUB}


class WorkflowHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/oracle.json":
            b, ct = json.dumps(ORACLE).encode(), "application/json"
        elif self.path in ROUTES:
            b, ct = ROUTES[self.path].encode(), "text/html"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ct)
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *args: object) -> None:
        return


def serve(port: int = 8765) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", port), WorkflowHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8765), WorkflowHandler).serve_forever()
