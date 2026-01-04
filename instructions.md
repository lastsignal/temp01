# main agenda

In order to work on a school project, I need to download a small LLM from `huggingface.io` named `distilbert/distilgpt2`.

## Step 1:
- Make sure Python installed in my machine and download the LLM in my machine. 
- Write a minimal test to communicate with the LLM

When we are done querying the local LLM, we go to the next step. 

## Step 2:
- Have the local LLM collaborate with Open AI through its API to get the second round of results before returning it. For collaboration, create a prompt using the original prompt plus the result of the first LLM call. Send the new prompt to OPEN AI and collect the new results. 

