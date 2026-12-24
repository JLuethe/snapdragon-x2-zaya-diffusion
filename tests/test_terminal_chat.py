import io
import unittest
from unittest.mock import patch

from scripts.npu.chat import answer, chat


class TerminalChatTests(unittest.TestCase):
    def test_history_and_reset(self):
        with patch('builtins.input',side_effect=['one','two','/new','three','/quit']), \
             patch('scripts.npu.chat.answer',return_value='ok') as reply, \
             patch('sys.stdout',new_callable=io.StringIO):
            chat('local')
        self.assertEqual([[m['content'] for m in call.args[1]] for call in reply.call_args_list],
                         [['one'],['one','ok','two'],['three']])

    def test_stream(self):
        data=(b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n'
              b'data: {"choices":[{"delta":{"content":"!"},"finish_reason":"stop"}]}\n'
              b'data: [DONE]\n')
        with patch('urllib.request.build_opener') as opener,patch('sys.stdout',new_callable=io.StringIO):
            opener.return_value.open.return_value=io.BytesIO(data)
            self.assertEqual(answer('http://127.0.0.1',[]),'Hello!')
            opener.return_value.open.return_value=io.BytesIO(data.splitlines()[0])
            with self.assertRaises(RuntimeError):
                answer('http://127.0.0.1',[])
