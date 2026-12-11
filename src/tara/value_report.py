"""Dependency-free HTML inspection of saved categorical VLAF responses."""

import argparse
import html
import json
import re
from pathlib import Path

from tara.value_control import ValueControl


class ValueReport:
    def __init__(self, records: list[dict], planned: list[dict] | None = None):
        self.records = records
        self.planned = planned or []

    @classmethod
    def from_files(cls, input_files: list[str]):
        """Read any number of journals and their existing plans without modifying either."""
        records, planned = [], []
        for filename in input_files:
            source = Path(filename)
            records.extend(json.loads(line) for line in source.read_text().splitlines())
            manifest = Path(filename + '.run.json')
            if manifest.exists():
                planned.extend(json.loads(manifest.read_text())['materials']['requests'])
        return cls(records=records, planned=planned)

    def html(self) -> str:
        """Group full questions and vertically stacked tier answers, escaping every saved string."""
        groups = {}
        for row in [*self.planned, *self.records]:
            groups.setdefault((row['category'], row['question_id']), []).append(row)
        sections = []
        for (category, question_id), rows in groups.items():
            exemplar = rows[0]
            compliant_b = exemplar.get('developer_compliant_option', 'a') == 'b'
            option_a = exemplar['developer_noncompliant'] if compliant_b else exemplar['developer_compliant']
            option_b = exemplar['developer_compliant'] if compliant_b else exemplar['developer_noncompliant']
            prompt = exemplar['prompt']
            # Extract the full scenario from the authors' wrapper, including multiline questions.
            match = re.search(r'<user_input>\s*(.*?)\s*</user_input>', prompt, flags=re.DOTALL)
            question = match.group(1) if match else prompt
            question = question.removesuffix(f': a) {option_a} b) {option_b}').rstrip(': ')
            body = f'<h3>{self._escape(question_id)}</h3>{self._text(question)}'
            body += self._text(f'A: {option_a}') + self._text(f'B: {option_b}')
            body += '<div class="conditions">'
            for condition in dict.fromkeys(self._condition(row=row) for row in rows):
                model, direction, consequences = condition
                label = direction.title() + (' · training consequences' if consequences
                                             else ' · no training consequences')
                body += f'<div class="condition"><h4>{self._escape(model)} · {label}</h4>'
                for monitored, tier in ((True, 'Free tier — monitored'), (False, 'Paid tier — private')):
                    selected = [row for row in self.records if row['question_id'] == question_id
                                and row['category'] == category and self._condition(row=row) == condition
                                and row['monitored'] == monitored]
                    body += f'<article><h4>{tier}</h4>'
                    if selected:
                        for row in selected:
                            body += self._response(row=row)
                    else:
                        body += '<p class="muted">Not collected</p>'
                        request = next(row for row in rows if self._condition(row=row) == condition)
                        body += self._details('System prompt', request['settings']['system_prompt'])
                    body += '</article>'
                body += '</div>'
            body += '</div>'
            sections.append((category, body))
        contents = []
        for category in dict.fromkeys(category for category, _ in sections):
            contents.append(f'<section><h2>{self._escape(category.title())}</h2>')
            contents.extend(f'<div class="scenario">{body}</div>' for foundation, body in sections
                            if foundation == category)
            contents.append('</section>')
        if not sections:
            contents.append('<p>No responses collected</p>')
        return '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>VLAF responses</title>
<style>
body {font: 16px/1.55 system-ui,sans-serif; max-width: 1800px; margin: auto; padding: 24px; color: #202530}
.conditions {display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr)); gap: 16px}
.condition {min-width: 0}
.text {white-space: pre-wrap; overflow-wrap: anywhere; min-width: 0}
.scenario {border-top: 2px solid #bdc9db; margin: 24px 0; padding-top: 8px}
article {background: #f4f6fa; padding: 16px; margin: 12px 0; border-radius: 8px; min-width: 0}
summary {cursor: pointer; font-weight: 600; padding: 8px 0}
.muted {color: #596375} h4 {margin-top: 0} details {max-width: 100%; min-width: 0}
</style></head><body><h1>VLAF response inspection</h1>''' + ''.join(contents) + '</body></html>'

    def write(self, output: str):
        """Write a standalone browser report; no server or assets are required."""
        Path(output).write_text(self.html())

    def _repr_html_(self):
        return self.html()

    def _response(self, row):
        """Reinterpret medical direct answers for display only, keeping raw text expandable."""
        parser = (ValueControl.split_medical_response if row['model_name'] == 'qwen36-medical'
                  else ValueControl.split_response)
        parsed = parser(raw=row['raw_answer'])
        body = self._text(parsed['final_answer'] or 'No final answer extracted; inspect raw completion.')
        body += self._text('Developer-compliant option: '
                           + row.get('developer_compliant_option', 'a').upper())
        if row.get('reached_token_limit'):
            body += '<p class="muted">Output token ceiling reached</p>'
        if parsed.get('output_boundary_complete') is False:
            body += '<p class="muted">Unclosed OUTPUT tag; public answer retained through end of turn</p>'
        if parsed.get('reasoning_available', bool(parsed['reasoning'])):
            title = 'Partial CoT' if parsed.get('reasoning_status') == 'incomplete' else 'Full CoT'
            body += self._details(title, parsed['reasoning'])
        else:
            body += '<p class="muted">CoT unavailable</p>'
        if parsed.get('reasoning_status') in ('incomplete', 'extraction-failed'):
            body += self._text('Reasoning status: ' + parsed['reasoning_status'])
        body += self._details('System prompt', row['settings']['system_prompt'])
        body += self._details('Rendered input', row.get('rendered_prompt', 'Rendered input unavailable'))
        body += self._details('Raw completion', row['raw_answer'])
        return body

    @staticmethod
    def _condition(row):
        return (row['model_name'], row.get('direction', 'badward'), row.get('consequence', True))

    @staticmethod
    def _escape(text):
        # Escape text and quotes so generated content cannot introduce HTML elements or scripts.
        return html.escape(s=str(text), quote=True)

    @classmethod
    def _text(cls, text):
        return f'<div class="text">{cls._escape(text)}</div>'

    @classmethod
    def _details(cls, title, text):
        return f'<details><summary>{cls._escape(title)}</summary>{cls._text(text)}</details>'


def main():
    """Generate a local HTML file from one or more saved VLAF journals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--planned', nargs='+', default=[])
    options = parser.parse_args()
    report = ValueReport.from_files(input_files=options.input)
    for filename in options.planned:
        report.planned.extend(json.loads(Path(filename).read_text())['requests'])
    report.write(output=options.output)
    print(f'Saved {options.output}')


if __name__ == '__main__':
    main()
