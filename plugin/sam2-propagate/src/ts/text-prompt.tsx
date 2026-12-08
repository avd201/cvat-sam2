// Copyright (C) 2026
//
// SPDX-License-Identifier: MIT

import React, { useEffect, useRef, useState } from 'react';
import Alert from 'antd/lib/alert';
import Button from 'antd/lib/button';
import Form from 'antd/lib/form';
import Input from 'antd/lib/input';
import Modal from 'antd/lib/modal';
import Select from 'antd/lib/select';
import { Label } from 'cvat-core-wrapper';
import { promptCapabilities, runTextPrompt, TextPromptMatch } from './service';

interface TextPromptDialogProps {
    jobId: number;
    frame: number;
    org: string;
    labels: Label[];
    addMasks: (matches: TextPromptMatch[], labelId: number) => Promise<void>;
    onClose: () => void;
}

export default function TextPromptDialog(props: TextPromptDialogProps): JSX.Element {
    const {
        jobId, frame, org, labels, addMasks, onClose,
    } = props;
    const [supported, setSupported] = useState<boolean | null>(null);
    const [prompt, setPrompt] = useState('');
    const [labelId, setLabelId] = useState<number | undefined>(labels.length === 1 ? labels[0].id : undefined);
    const [matches, setMatches] = useState<TextPromptMatch[] | null>(null);
    const [busy, setBusy] = useState(false);
    const [adding, setAdding] = useState(false);
    const [error, setError] = useState('');
    const request = useRef<AbortController | null>(null);

    useEffect(() => {
        const controller = new AbortController();
        promptCapabilities(controller.signal).then(setSupported).catch((reason: Error) => {
            if (!controller.signal.aborted) setError(reason.message);
        });
        return () => {
            controller.abort();
            request.current?.abort();
        };
    }, []);

    const findMasks = async (): Promise<void> => {
        const controller = new AbortController();
        request.current = controller;
        setBusy(true);
        setError('');
        setMatches(null);
        try {
            setMatches(await runTextPrompt({
                job_id: jobId, frame, org, text_prompt: prompt.trim(),
            }, controller.signal));
        } catch (reason) {
            if (!controller.signal.aborted) setError((reason as Error).message);
        } finally {
            request.current = null;
            if (!controller.signal.aborted) setBusy(false);
        }
    };

    const add = async (): Promise<void> => {
        if (!matches?.length || labelId === undefined) return;
        setAdding(true);
        setError('');
        try {
            await addMasks(matches, labelId);
            onClose();
        } catch (reason) {
            setError((reason as Error).message);
            setAdding(false);
        }
    };

    return (
        <Modal
            open
            title={`Segment frame ${frame} with text`}
            maskClosable={false}
            closable={!adding}
            keyboard={!adding}
            onCancel={onClose}
            footer={[
                <Button key='close' disabled={adding} onClick={onClose}>{busy ? 'Cancel' : 'Close'}</Button>,
                <Button
                    key='find'
                    type={matches?.length ? 'default' : 'primary'}
                    loading={busy}
                    disabled={!supported || !prompt.trim() || adding}
                    onClick={findMasks}
                >
                    Find masks
                </Button>,
                matches?.length ? (
                    <Button key='add' type='primary' loading={adding} disabled={labelId === undefined} onClick={add}>
                        {matches.length === 1 ? 'Add mask' : `Add ${matches.length} masks`}
                    </Button>
                ) : null,
            ]}
        >
            {error && <Alert type='error' showIcon message={error} />}
            {supported === false && <Alert type='info' showIcon message='Text prompts require a SAM 3.1 deployment.' />}
            {supported === null && !error && <p>Checking model support…</p>}
            {supported && (
                <Form layout='vertical'>
                    <Form.Item label='Describe the objects to segment' htmlFor='sam-text-prompt'>
                        <Input
                            id='sam-text-prompt'
                            placeholder='e.g. red bicycle'
                            maxLength={256}
                            value={prompt}
                            disabled={busy || adding}
                            onChange={(event) => {
                                setPrompt(event.target.value);
                                setMatches(null);
                                setError('');
                            }}
                        />
                    </Form.Item>
                    <Form.Item label='CVAT label' htmlFor='sam-text-label'>
                        <Select
                            id='sam-text-label'
                            placeholder='Choose a label'
                            options={labels.map((label) => ({ value: label.id, label: label.name }))}
                            value={labelId}
                            disabled={adding}
                            onChange={setLabelId}
                        />
                    </Form.Item>
                    {matches && (
                        <p role='status'>
                            {matches.length === 0 ? 'No matching objects found.' :
                                `Found ${matches.length} ${matches.length === 1 ? 'mask' : 'masks'}.`}
                        </p>
                    )}
                </Form>
            )}
        </Modal>
    );
}
