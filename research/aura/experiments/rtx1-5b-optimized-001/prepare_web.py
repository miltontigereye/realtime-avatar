"""Adapt the existing demo UI for both native profiles; no new UI dependencies."""
from pathlib import Path
root = Path(__file__).resolve().parent
p = root / 'web/static/index.html'
s = p.read_text().replace('672 × 448', '768 × 512')
s = s.replace('value="aura-1.3b" checked', 'value="aura-1.3b"')
anchor = '      </fieldset>'
row = '        <label class="model-option"><input type="radio" name="model" value="aura-5b" checked><span class="radio-indicator"></span><span><strong>5B <em>HIGHER DETAIL</em></strong><small>1280 × 704 · 25 fps playback</small></span></label>\n'
if 'value="aura-5b"' not in s:
    s = s.replace(anchor, row + anchor, 1)
s = s.replace('app.js?v=lighttae-live-edge-1', 'app.js?v=5b-native-1')
s = s.replace('Compile 1.3B for faster generation', 'Use the optimized model profile')
s = s.replace('Both models are ready to select.', 'Both models use optimized profiles. First use warms up the selected model.')
s = s.replace('Audio and portraits stay on this machine.', 'Audio and portraits are processed on the GPU server.')
s = s.replace(' Fast decoding may soften fine facial details.', '')
s = s.replace('The generated video includes synchronized sound.',
              'The generated video includes synchronized sound. Fast decoding may soften fine facial details.')
p.write_text(s)
p = root / 'web/static/app.js'
s = p.read_text()
# Compilation is mandatory in the deployed profiles; keep the hidden control inert.
s = s.replace("$('compile').disabled = busy || selectedModel() === 'aura-5b';", "$('compile').disabled = true;")
s = s.replace("$('compile').disabled = selectedModel() === 'aura-5b';", "$('compile').disabled = true;")
s = s.replace('5B uses automatic memory offloading on smaller GPUs. Compilation is disabled for this model.',
              'The first 5B session warms up before audio input starts. Generation may trail playback.')
s = s.replace('avc1.42C01F', 'avc1.42C028')
p.write_text(s)
p = root / 'web/server.py'
s = p.read_text().replace('model, compile_model, image_data = "aura-1.3b", False, None',
                         'model, compile_model, image_data = "aura-5b", False, None')
p.write_text(s)
p = root / 'web/media.py'
s = p.read_text().replace('"-level:v", "3.1"', '"-level:v", "4.0"')
p.write_text(s)
