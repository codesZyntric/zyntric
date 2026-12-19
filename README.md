# Zyntric

Zyntric is a chatbot developed using Python and Flask that allows users to ask questions, search the internet and retrieve information from PDF documents. It also includes an admin panel through which specific information can be restricted from appearing in chatbot responses.

The main idea behind this project is to explore how a chatbot can provide useful information while maintaining control over what information is disclosed to the user.

## Problem Statement

A chatbot that retrieves information from documents may also disclose information that should remain private. For example, a college database may contain faculty names, subjects, qualifications, salaries and other personal details.

While answering a general question about a faculty member, the chatbot may unintentionally reveal sensitive information.

This project attempts to solve this problem by introducing a filtering mechanism that identifies restricted information and removes or replaces it with a predefined response.

## Objectives

- Develop a chatbot capable of answering general questions.
- Retrieve relevant information from PDF documents.
- Allow administrators to restrict specific words or phrases.
- Replace restricted information with predefined responses.
- Preserve the remaining information while filtering restricted content.
- Support multiple AI providers through a common backend.

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Backend programming |
| Flask | Web application framework |
| HTML | Webpage structure |
| CSS | Styling |
| JavaScript | Frontend interactions |
| SQLite | Database management |
| SQLAlchemy | Database operations |
| PyMuPDF | PDF text extraction |
| BeautifulSoup | Web content extraction |
| FAISS | Vector similarity search |
| Groq API | AI response generation |
| Gemini API | AI response generation |
| OpenRouter API | Alternative AI provider |

## Features

- General chatbot conversations
- PDF upload and question answering
- Internet search
- Custom word and phrase restrictions
- Alternative response generation
- Multiple AI provider support
- Automatic provider switching
- Conversation history
- Admin authentication
- Dark and light themes

## Working Principle

The application processes a user request through the following steps.

1. The user enters a question through the chatbot interface.
2. The backend receives and processes the question.
3. The filtering module checks for applicable restrictions.
4. Relevant information is retrieved from the available sources.
5. Restricted information is identified and filtered.
6. The permitted information is passed to the selected AI provider.
7. The generated response is checked again before being displayed.

When a user directly requests restricted information, the application can return the predefined response without making an external AI request.

## Information Filtering

The administrator can create a restriction using two fields.

- Restricted word or phrase
- Alternative response

For example, consider the following fictional faculty record.

| Field | Information |
|-------|-------------|
| Name | Rajeev |
| Subject | Data Structures and Algorithms |
| Experience | 9 years |
| Salary | ₹87,000 |
| Room | 201 |

Suppose the administrator restricts the word `Salary` and sets the following alternative response.

> Salary information is confidential.

If a user asks "Who is Rajeev?", the expected response is:

> Rajeev teaches Data Structures and Algorithms. He has 9 years of experience and is assigned Room 201. Salary information is confidential.

The remaining information is preserved while the restricted field is excluded.

## PDF Processing

The application uses PyMuPDF to extract text and tabular information from uploaded PDF documents.

The extracted content is divided into smaller sections so that relevant information can be retrieved when a user asks a question.

The PDF processing module also considers the position of words when extracting information from tables. This helps associate column headings with their corresponding values.

For example, restricting a salary column requires identifying both the column heading and the values associated with it.

## Project Structure

```text
zyntric/
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .env.example
│
├── core/
│   ├── orchestrator.py
│   ├── policy_engine.py
│   ├── sanitizer.py
│   ├── response_validator.py
│   ├── response_override.py
│   └── context_manager.py
│
├── providers/
│   ├── groq_provider.py
│   ├── gemini_provider.py
│   ├── openrouter_provider.py
│   └── router.py
│
├── knowledge/
│   ├── pdf_reader.py
│   ├── document_chunker.py
│   ├── retriever.py
│   ├── vector_store.py
│   └── web_search.py
│
├── database/
│   ├── connection.py
│   └── models.py
│
├── routes/
├── templates/
├── static/
├── uploads/
└── tests/
```

## Installation

### Prerequisites

- Python 3.10 or above
- pip
- Internet connection
- API key from at least one supported cloud provider

### Step 1. Create a virtual environment

```powershell
python -m venv .venv
```

### Step 2. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3. Install dependencies and configure the application

Run the setup script from the project directory.

```powershell
.\setup.ps1
```

The setup script installs the required dependencies, initializes the database and creates the environment configuration file if it does not already exist.

### Step 4. Configure API keys

Open the `.env` file and configure at least one supported AI provider.

```env
GROQ_API_KEY=your_api_key
GEMINI_API_KEY=your_api_key
OPENROUTER_API_KEY=your_api_key
```

Leave unused API key fields empty.

API keys can be obtained from the following websites.

- [Groq](https://console.groq.com/keys)
- [Google AI Studio](https://aistudio.google.com/apikey)
- [OpenRouter](https://openrouter.ai/settings/keys)

The `.env` file should not be uploaded to a public repository.

### Step 5. Run the application

```powershell
python app.py
```

Open the following address in a web browser.

```text
http://127.0.0.1:5000
```

## Admin Panel

The admin panel can be accessed at:

```text
http://127.0.0.1:5000/admin
```

The administrator can perform the following operations.

- Add, update and delete restrictions.
- Configure alternative responses.
- Manage uploaded documents.
- Check AI provider connectivity.
- Test restriction rules.
- View application logs.

## AI Provider Management

The application supports multiple AI providers.

| Provider | Default preference |
|----------|--------------------|
| Groq | Primary |
| Gemini | Secondary |
| OpenRouter | Backup |

When a provider encounters a temporary service failure or reaches its usage limit, the application can switch to another eligible provider.

The availability of each provider depends on its configuration and API usage limits.

## Testing

The project includes automated tests for document processing, information filtering, API routing and chatbot functionality.

Run the backend tests using:

```powershell
python -m pytest tests/test_partial_disclosure_regression.py -v
```

To run the complete test suite, install the Chromium browser required by Playwright.

```powershell
python -m playwright install chromium
python -m pytest tests -v
```

Some of the test cases include:

- Direct restricted questions.
- Indirect requests for restricted information.
- Filtering information from PDF tables.
- Preserving unrestricted information.
- Multiple restrictions in a document.
- Conversation history filtering.
- API provider fallback.
- Response validation.

## Challenges Faced

One of the main challenges during development was extracting and filtering information from PDF tables.

In some PDF documents, column headings and their corresponding values were extracted as separate lines. As a result, removing a restricted heading did not always remove the associated value.

To address this issue, coordinate-based table extraction was added to identify relationships between headings and individual cells.

Another challenge was reducing chatbot response time while maintaining the filtering process. Caching, connection reuse and avoiding unnecessary API requests were used to reduce processing overhead.

## Limitations

- Response accuracy depends on the selected AI model.
- Cloud API providers have usage limits.
- Scanned PDFs may require additional OCR support.
- Complex document layouts may affect extraction accuracy.
- Semantic filtering may occasionally produce incorrect matches.
- The current filtering mechanism does not guarantee complete confidentiality.
- Uploaded documents and extracted data require appropriate local storage protection.

The application should be tested with fictional or non-sensitive data before considering its use with confidential documents.

## Future Improvements

- Improve PDF table extraction accuracy.
- Add better OCR support for scanned documents.
- Improve multilingual information filtering.
- Reduce response latency.
- Support additional document formats.
- Implement more detailed user access permissions.
- Improve the accuracy of contextual restriction detection.

## Conclusion

Zyntric demonstrates how natural language processing, information retrieval, database management and web development can be combined to build a chatbot with customizable information filtering.

The project also explores the limitations of keyword-based filtering and the importance of understanding the relationship between different pieces of information within a document.