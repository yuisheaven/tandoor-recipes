import json
from io import BytesIO
from unittest.mock import patch

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse
from PIL import Image

from cookbook.models import AiProvider


@pytest.fixture
def ai_provider(space_1):
    return AiProvider.objects.create(
        name='test_provider',
        space=space_1,
        api_key='test-key',
        model_name='test-model',
    )


@pytest.fixture
def ai_space(space_1, ai_provider):
    space_1.ai_provider = ai_provider
    space_1.save()
    return space_1


def _make_pdf_file(pages=1, name='recipe.pdf'):
    imgs = [Image.new('RGB', (200, 260), 'white') for _ in range(pages)]
    buf = BytesIO()
    imgs[0].save(buf, format='PDF', save_all=True, append_images=imgs[1:])
    buf.seek(0)
    return SimpleUploadedFile(name, buf.read(), content_type='application/pdf')


def _make_png_file():
    img = Image.new('RGB', (1, 1), color='red')
    buf = BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    return SimpleUploadedFile('test.png', buf.read(), content_type='image/png')


class _FakeChoice:
    def __init__(self, content):
        self.message = type('Msg', (), {'content': content})()


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


RECIPE_JSON = json.dumps({'name': 'Test Recipe', 'recipeIngredient': [], 'recipeInstructions': []})


def _content_parts(mock_completion):
    return mock_completion.call_args.kwargs['messages'][0]['content']


# Patch the downstream scrape helpers so the success path returns 200 cleanly
# without requiring a real recipe_scrapers schema object.
SCRAPE_PATCHES = [
    patch('cookbook.views.api.scrape_html', return_value=object()),
    patch('cookbook.views.api.helper.get_from_scraper', return_value={'name': 'Test Recipe', 'keywords': []}),
]


@pytest.mark.django_db
class TestAiImportPdf:
    @patch('cookbook.views.api.supports_pdf_input', return_value=True)
    @patch('cookbook.views.api.completion')
    def test_pdf_capable_model_sends_file_part(self, mock_completion, _supports, ai_space, a1_s1):
        for p in SCRAPE_PATCHES:
            p.start()
        try:
            mock_completion.return_value = _FakeResponse(RECIPE_JSON)

            response = a1_s1.post(
                reverse('api_ai_import'),
                {
                    'ai_provider_id': ai_space.ai_provider.pk,
                    'text': '',
                    'recipe_id': '',
                    'file': _make_pdf_file(pages=1),
                },
            )

            assert response.status_code == 200
            parts = _content_parts(mock_completion)
            file_parts = [p for p in parts if p.get('type') == 'file']
            image_parts = [p for p in parts if p.get('type') == 'image_url']
            assert len(file_parts) == 1
            assert file_parts[0]['file']['file_data'].startswith('data:application/pdf;base64,')
            assert len(image_parts) == 0
        finally:
            patch.stopall()

    @patch('cookbook.views.api.supports_pdf_input', return_value=False)
    @patch('cookbook.views.api.completion')
    def test_ollama_model_sends_per_page_image_parts(self, mock_completion, _supports, ai_space, a1_s1):
        for p in SCRAPE_PATCHES:
            p.start()
        try:
            mock_completion.return_value = _FakeResponse(RECIPE_JSON)

            response = a1_s1.post(
                reverse('api_ai_import'),
                {
                    'ai_provider_id': ai_space.ai_provider.pk,
                    'text': '',
                    'recipe_id': '',
                    'file': _make_pdf_file(pages=2),
                },
            )

            assert response.status_code == 200
            parts = _content_parts(mock_completion)
            image_parts = [p for p in parts if p.get('type') == 'image_url']
            file_parts = [p for p in parts if p.get('type') == 'file']
            assert len(image_parts) == 2
            for part in image_parts:
                assert part['image_url'].startswith('data:image/jpeg;base64,')
            assert len(file_parts) == 0
        finally:
            patch.stopall()

    @patch('cookbook.views.api.supports_pdf_input', return_value=False)
    @patch('cookbook.views.api.completion')
    def test_page_cap_enforced(self, mock_completion, _supports, ai_space, a1_s1, settings):
        settings.AI_PDF_MAX_PAGES = 3
        for p in SCRAPE_PATCHES:
            p.start()
        try:
            mock_completion.return_value = _FakeResponse(RECIPE_JSON)

            a1_s1.post(
                reverse('api_ai_import'),
                {
                    'ai_provider_id': ai_space.ai_provider.pk,
                    'text': '',
                    'recipe_id': '',
                    'file': _make_pdf_file(pages=10),
                },
            )

            parts = _content_parts(mock_completion)
            image_parts = [p for p in parts if p.get('type') == 'image_url']
            assert len(image_parts) == 3
        finally:
            patch.stopall()

    @patch('cookbook.views.api.supports_pdf_input', return_value=False)
    @patch('cookbook.views.api.completion')
    def test_corrupt_pdf_falls_back_to_file_part(self, mock_completion, _supports, ai_space, a1_s1):
        for p in SCRAPE_PATCHES:
            p.start()
        try:
            mock_completion.return_value = _FakeResponse(RECIPE_JSON)
            corrupt_pdf = SimpleUploadedFile('bad.pdf', b'%PDF-1.4 this is not a real pdf', content_type='application/pdf')

            response = a1_s1.post(
                reverse('api_ai_import'),
                {
                    'ai_provider_id': ai_space.ai_provider.pk,
                    'text': '',
                    'recipe_id': '',
                    'file': corrupt_pdf,
                },
            )

            parts = _content_parts(mock_completion)
            file_parts = [p for p in parts if p.get('type') == 'file']
            image_parts = [p for p in parts if p.get('type') == 'image_url']
            assert len(file_parts) == 1
            assert len(image_parts) == 0
            assert response.status_code == 200
        finally:
            patch.stopall()

    @patch('cookbook.views.api.completion')
    def test_non_pdf_non_image_returns_400(self, mock_completion, ai_space, a1_s1):
        bad_file = SimpleUploadedFile('x.bin', b'not a pdf or image', content_type='application/octet-stream')

        response = a1_s1.post(
            reverse('api_ai_import'),
            {
                'ai_provider_id': ai_space.ai_provider.pk,
                'text': '',
                'recipe_id': '',
                'file': bad_file,
            },
        )

        assert response.status_code == 400
        data = json.loads(response.content)
        assert data['error'] is True
        mock_completion.assert_not_called()

    @patch('cookbook.views.api.supports_pdf_input', return_value=True)
    @patch('cookbook.views.api.completion')
    def test_image_import_unchanged(self, mock_completion, _supports, ai_space, a1_s1):
        for p in SCRAPE_PATCHES:
            p.start()
        try:
            mock_completion.return_value = _FakeResponse(RECIPE_JSON)

            response = a1_s1.post(
                reverse('api_ai_import'),
                {
                    'ai_provider_id': ai_space.ai_provider.pk,
                    'text': '',
                    'recipe_id': '',
                    'file': _make_png_file(),
                },
            )

            assert response.status_code == 200
            parts = _content_parts(mock_completion)
            image_parts = [p for p in parts if p.get('type') == 'image_url']
            assert len(image_parts) == 1
            assert image_parts[0]['image_url'].startswith('data:image/png;base64,')
        finally:
            patch.stopall()

    @patch('cookbook.views.api.completion')
    def test_text_branch_unchanged(self, mock_completion, ai_space, a1_s1):
        for p in SCRAPE_PATCHES:
            p.start()
        try:
            mock_completion.return_value = _FakeResponse(RECIPE_JSON)

            response = a1_s1.post(
                reverse('api_ai_import'),
                {
                    'ai_provider_id': ai_space.ai_provider.pk,
                    'text': '2 cups flour, 1 tsp salt',
                    'recipe_id': '',
                },
            )

            assert response.status_code == 200
            parts = _content_parts(mock_completion)
            text_parts = [p for p in parts if p.get('type') == 'text']
            assert len(text_parts) == 2
        finally:
            patch.stopall()